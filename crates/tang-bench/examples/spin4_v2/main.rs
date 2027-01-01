//! The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `$LM_OUT/text_<tag>_<seed>.json` (default /tmp/opencode/threads3/text).
//! `LM_TOKENS=<dir> LM_VOCAB=<n>`: token shards in place of bytes (tokens.rs).
//! `LM_CHAT=<dir>` with them: the chat stage from `LM_INIT` (chat.rs).
//! `LM_SAVE_EVERY=<n>`, `LM_RESUME=<file>`, `LM_EVAL_EVERY=<n>`: checkpoints
//! inside one run and a run continued from one (ckpt.rs).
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
mod tasks;
mod tokens;
mod chat;
mod ckpt;
use ir::{input_index, lm_forward, lm_train, ns_residual, spin_extras, Arch, Init, LmDims, LmGraph, SpinOpts};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Module, Parameter, Rng, SpinBlock};

/// `LM_VOCAB` (default 256: bytes).
fn vocab() -> usize {
    env_or("LM_VOCAB", 256)
}

/// v2 training: `LM_CORE=1` with `LM_PRE > 0` detached pre-loops per window.
fn v2_pre() -> usize {
    if ir::core_mode() {
        env_or("LM_PRE", 0)
    } else {
        0
    }
}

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
            omap: env_or("LM_OMAP", 0) == 1,
            anc: env_or("LM_ANC", 0) == 1,
            anc_init: env_or("LM_ANC_INIT", 0.3),
            route: env_or("LM_ROUTE", 0),
            window: env_or("LM_WINDOW", 0),
            banded: env_or("LM_BANDED", 0) == 1,
            low: env_or("LM_LOWRANK", 0) == 1,
            ns_one: env_or("LM_NS_ONE", 0) == 1,
            fmem: env_or("LM_FMEM", 0) == 1,
            flat: env_or("LM_FLAT", 0) == 1,
            rframe: env_or("LM_RFRAME", 0) == 1,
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
        if self.spin() && v2_pre() > 0 {
            (self.passes, true)
        } else if self.spin() && self.rand_passes > 0 {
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
            vocab: vocab(),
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
        let mut out = vec![randn(&[vocab(), d], 200 + self.seed, 0.35)];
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
                        // `LM_DECAY_HL` (comma list of half-lives in tokens, 0 = no
                        // decay): router group g starts at entry g mod len
                        Init::DecayBias => match std::env::var("LM_DECAY_HL") {
                            Ok(v) => {
                                let hl: Vec<f64> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                                let route: usize = env_or("LM_ROUTE", 0);
                                let gs = if route > 0 { len / route } else { 1 };
                                (0..len)
                                    .map(|i| match hl[(i / gs) % hl.len()] {
                                        h if h <= 0.0 => -30.0,
                                        h => ((std::f64::consts::LN_2 / h).exp() - 1.0).ln(),
                                    })
                                    .collect()
                            }
                            Err(_) => vec![-4.0; len],
                        },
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
                    // `LM_FRAME_U0=1`: conn_u starts at zero, so every rotor is
                    // the identity and the block starts as its RoPE twin
                    if env_or("LM_FRAME_U0", 0) == 1 {
                        out.push(vec![0.0; f * n * n]);
                    } else {
                        out.push(randn(&[f, n, n], seed + 20, scale));
                    }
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
        out.push(randn(&[vocab(), d], 300 + self.seed, 0.35));
        out.push(vec![0.0; vocab()]);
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

/// `LM_GRAPH=1`: a step replays a captured CUDA graph (one per weight
/// ping-pong layout) instead of launching every kernel.
fn graph_on() -> bool {
    std::env::var("LM_GRAPH").is_ok_and(|v| v == "1")
}

fn cuda() -> Runtime {
    let rt = if graph_on() { Runtime::cuda_capturable() } else { Runtime::cuda() }
        .expect("needs the CUDA backend (an NVIDIA GPU, --features cuda)");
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
    // `LM_SRC_DUMP = dir`: every kernel's source (one subdirectory per compiled program)
    if let Ok(dir) = std::env::var("LM_SRC_DUMP") {
        static PROGRAMS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = format!("{dir}/p{}", PROGRAMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, k) in program.kernels.iter().enumerate() {
            let head = format!("// kernel {i}: points {}, count {}, workgroup {}\n", k.points, k.count, k.workgroup_size);
            std::fs::write(format!("{dir}/k{i:04}.cu"), head + &k.source).unwrap();
        }
    }
    // `LM_BUFS=n`: the n largest buffers; `LM_MEMPLAN=1`: buffers with
    // disjoint lifetimes share one allocation
    if let Ok(n) = std::env::var("LM_BUFS") {
        let mut bs: Vec<_> = program.buffers.iter().map(|b| (b.len, b.node)).collect();
        bs.sort_by(|a, b| b.0.cmp(&a.0));
        let total: usize = bs.iter().map(|b| b.0).sum();
        println!("buffers: {} total {:.0} MiB", bs.len(), total as f64 * 4.0 / 1048576.0);
        for (len, node) in bs.iter().take(n.parse().unwrap_or(20)) {
            println!("  {:.0} MiB n{} {:?}", *len as f64 * 4.0 / 1048576.0, node.index(), cg.shape(*node));
        }
    }
    KSHAPES.with(|k| {
        *k.borrow_mut() = program
            .kernels
            .iter()
            .map(|kn| {
                let dims = |t: TensorId| cg.shape(t).iter().map(|d| d.n()).collect::<Vec<usize>>();
                (dims(kn.node), kn.reads.iter().map(|&r| dims(r)).collect())
            })
            .collect();
    });
    let prog = if std::env::var("LM_MEMPLAN").is_ok_and(|v| v == "1") {
        let mut plan = cg.plan_memory(&program, &couts, &[]);
        // an output is swapped with its input after the step (weights,
        // optimizer state), so it keeps a slot of its own
        for &o in &couts {
            let node = program.storage(o);
            let Some(i) = program.buffers.iter().position(|b| b.node == node) else { continue };
            let s = plan.slot[i];
            if plan.slot.iter().filter(|&&x| x == s).count() > 1 {
                plan.slot[i] = plan.slot_words.len();
                plan.slot_words.push(program.buffers[i].format.words(program.buffers[i].len).max(1));
                plan.slot_input.push(None);
            }
        }
        let words: usize = plan.slot_words.iter().sum();
        println!("memory plan: {} slots, {:.0} MiB", plan.slot_words.len(), words as f64 * 4.0 / 1048576.0);
        Program::planned(rt, program, &refs, &plan)
    } else {
        Program::new(rt, program, &refs)
    };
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
    let logits = take(batch * ctx * vocab());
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
            if std::env::var("LM_EXACT_COMPILED").is_ok() {
                // the rewritten graph through the interpreter: which half is wrong
                let (cg, co) = compile_with_barriers(&lm.graph, &[lm.nll], &lm.boundaries);
                let got = cg.eval(&ins, &co).remove(0);
                let worst = got[..n].iter().zip(&want[..n]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                println!("rewritten graph in the interpreter: worst |diff| {worst:.3e} nats");
                if std::env::var("LM_EXACT_NODES").is_ok() {
                    // every buffer of the lowered program against the
                    // interpreter of the same rewritten graph
                    let mats: Vec<TensorId> = cg.materialized(&co).into_iter().map(|(t, _)| t).collect();
                    let wants = cg.eval(&ins, &mats);
                    let in32 = to_f32(&ins);
                    let refs: Vec<&[f32]> = in32.iter().map(|v| v.as_slice()).collect();
                    let lowered = cg.to_cuda_with(&mats, false);
                    let sources: Vec<(usize, String)> = lowered.kernels.iter().map(|k| (k.node.index(), k.source.clone())).collect();
                    let p2 = Program::new(rt, lowered, &refs);
                    p2.run(rt);
                    let mut shown = 0;
                    for (t, w) in mats.iter().zip(&wants) {
                        let got = to_f64(&p2.read(rt, *t));
                        let e = rel_err(&got, w);
                        if e > 1e-3 && shown < 6 {
                            shown += 1;
                            println!("node {} shape {:?} rel err {e:.2e}", t.index(), cg.shape(*t));
                            if let (Ok(dir), Some((_, src))) = (std::env::var("TANG_DUMP"), sources.iter().find(|(n, _)| *n == t.index())) {
                                std::fs::write(format!("{dir}/wrong_n{}.cu", t.index()), src).unwrap();
                            }
                        }
                    }
                    println!("{} buffers checked, {shown}+ wrong", mats.len());
                }
            }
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

/// Rows `[window][seq]` of each tensor `pick` names, from a forward program
/// of batch `batch` (the last, short chunk is padded and cut).
fn eval_outs(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    windows: &[(Vec<f32>, Vec<f32>)],
    batch: usize,
    pick: impl Fn(&LmGraph) -> Vec<TensorId>,
) -> Vec<Vec<Vec<f32>>> {
    let seq = windows[0].0.len();
    let lm = lm_forward(&cfg.dims(batch, seq, cfg.passes, false));
    // the loss rides along so that every input stays bound
    let mut outs = pick(&lm);
    let picked = outs.len();
    outs.push(lm.nll);
    let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
    let (prog, couts) = compile(rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let (tok, tgt) = (
        prog.input(input_index(&lm.graph, lm.tokens)),
        prog.input(input_index(&lm.graph, lm.targets)),
    );
    let mut res = vec![Vec::new(); picked];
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
        for (r, o) in res.iter_mut().zip(&couts) {
            let v = prog.read(rt, *o);
            r.extend(v.chunks(seq).take(chunk.len()).map(|row| row.to_vec()));
        }
    }
    res
}

/// `LM_HALT_REPORT=1` (core mode, trained weights): how much each token's
/// state still moves in each core round, and the validation bpc when a token
/// stops looping once its move falls under a threshold. Thresholds and moves
/// are relative to the state's length (√fibers). Written to
/// `$LM_OUT/halt_report_<tag>.json`.
fn halt_report(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], val: &[u8], ctx: usize, tag: &str) {
    let bytes: usize = env_or("LM_VAL_BYTES", 1_000_000);
    let batch: usize = env_or("LM_EVAL_BATCH", 16);
    let windows = tiles(val, bytes, ctx);
    let norm = (cfg.fibers as f64).sqrt();
    let bits = |v: f64| v / std::f64::consts::LN_2;
    let mean = |rows: &[Vec<f32>]| rows.iter().flatten().map(|&v| v as f64).sum::<f64>() / (rows.len() * ctx) as f64;
    let max_rounds: usize = env_or("LM_HALT_ROUNDS", 12);
    let saved_loop = std::env::var("LM_LOOP").ok();
    let mut json = String::from("{\n");
    // fixed rounds, no halting: the move of every round
    std::env::set_var("LM_LOOP", max_rounds.to_string());
    std::env::set_var("LM_HALT_EPS", "0");
    let res = eval_outs(rt, cfg, params, &windows, batch, |lm| lm.round_deltas.clone());
    json.push_str("  \"move_by_round\": [\n");
    for (r, rows) in res.iter().enumerate() {
        let mut v: Vec<f64> = rows.iter().flatten().map(|&d| (d as f64).max(0.0).sqrt() / norm).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let under = |x: f64| v.partition_point(|&e| e < x) as f64 / v.len() as f64;
        println!(
            "round {:>2}: move mean {m:.4} median {:.4} p90 {:.4} p99 {:.4}; under 0.05: {:.3}, under 0.1: {:.3}, under 0.2: {:.3}",
            r + 1, q(0.5), q(0.9), q(0.99), under(0.05), under(0.1), under(0.2)
        );
        json.push_str(&format!(
            "    {{\"round\": {}, \"mean\": {m:.5}, \"median\": {:.5}, \"p90\": {:.5}, \"p99\": {:.5}, \"under_0.05\": {:.4}, \"under_0.1\": {:.4}, \"under_0.2\": {:.4}}}{}\n",
            r + 1, q(0.5), q(0.9), q(0.99), under(0.05), under(0.1), under(0.2),
            if r + 1 == res.len() { "" } else { "," }
        ));
    }
    json.push_str("  ],\n  \"fixed_rounds\": [\n");
    // fixed rounds, the reference
    std::env::remove_var("LM_HALT_EPS");
    let fixed: Vec<usize> = vec![1, 2, 3, 4, 6, 8];
    for (i, r) in fixed.iter().enumerate() {
        std::env::set_var("LM_LOOP", r.to_string());
        let nll = eval_outs(rt, cfg, params, &windows, batch, |lm| vec![lm.nll]).remove(0);
        let b = bits(mean(&nll));
        println!("fixed {r} rounds: val {b:.4} bpc");
        json.push_str(&format!("    {{\"rounds\": {r}, \"val_bpc\": {b:.4}}}{}\n", if i + 1 == fixed.len() { "" } else { "," }));
    }
    json.push_str("  ],\n  \"halting\": [\n");
    // per-token halting, up to `max_rounds`
    std::env::set_var("LM_LOOP", max_rounds.to_string());
    let taus: Vec<f64> = vec![0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5];
    for (i, tau) in taus.iter().enumerate() {
        std::env::set_var("LM_HALT_EPS", (tau * norm).to_string());
        let mut res = eval_outs(rt, cfg, params, &windows, batch, |lm| vec![lm.nll, lm.halt_rounds.unwrap()]);
        let used = res.remove(1);
        let nll = res.remove(0);
        let (b, u) = (bits(mean(&nll)), mean(&used));
        let mut hist = vec![0usize; max_rounds + 1];
        for &r in used.iter().flatten() {
            hist[(r.round() as usize).min(max_rounds)] += 1;
        }
        let total = (used.len() * ctx) as f64;
        let share: Vec<String> = hist[1..].iter().map(|&c| format!("{:.4}", c as f64 / total)).collect();
        println!("halt at move < {tau}: val {b:.4} bpc, mean rounds {u:.3}, share by rounds 1.. [{}]", share.join(", "));
        json.push_str(&format!(
            "    {{\"threshold\": {tau}, \"val_bpc\": {b:.4}, \"mean_rounds\": {u:.4}, \"share_by_rounds\": [{}]}}{}\n",
            share.join(", "),
            if i + 1 == taus.len() { "" } else { "," }
        ));
    }
    json.push_str("  ]\n}\n");
    std::env::remove_var("LM_HALT_EPS");
    match saved_loop {
        Some(v) => std::env::set_var("LM_LOOP", v),
        None => std::env::remove_var("LM_LOOP"),
    }
    let out = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/v2".into());
    let path = format!("{out}/halt_report_{tag}.json");
    std::fs::write(&path, json).unwrap();
    println!("wrote {path}");
}

thread_local! {
    /// Output and input shapes of every kernel of the program built last.
    static KSHAPES: std::cell::RefCell<Vec<(Vec<usize>, Vec<Vec<usize>>)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `LM_PROFILE = N`: N training steps (from step `LM_PROFILE_AT`, default 20)
/// run one kernel at a time with a device sync around each. Written to
/// `<LM_OUT>/profile_<tag>.json`; with `--features otel` every step and
/// kernel is also a span (`TANG_OTEL_FILE`).
struct Profile {
    shapes: Vec<(Vec<usize>, Vec<Vec<usize>>)>,
    kernel_ns: Vec<u64>,
    phase_ns: std::collections::BTreeMap<&'static str, u64>,
    steps: usize,
    plain_ns: u64,
    plain_steps: usize,
}

impl Profile {
    fn phase(&mut self, name: &'static str, t: Instant) {
        *self.phase_ns.entry(name).or_default() += t.elapsed().as_nanos() as u64;
    }

    fn run(&mut self, rt: &Runtime, prog: &Program, step: usize) {
        let wall0 = std::time::SystemTime::now();
        #[cfg(feature = "otel")]
        let mut spans = Vec::new();
        rt.sync();
        for &i in prog.order() {
            // `LM_PROFILE_REP = K`: K launches per sync, so the wait for the
            // device (milliseconds on a shared card) is spread over K runs
            let reps: u64 = env_or("LM_PROFILE_REP", 1);
            let (w, t) = (std::time::SystemTime::now(), Instant::now());
            for _ in 0..reps {
                prog.run_kernel(rt, i);
            }
            rt.sync();
            let ns = t.elapsed().as_nanos() as u64 / reps;
            self.kernel_ns[i] += ns;
            #[cfg(feature = "otel")]
            spans.push((i, w, w + std::time::Duration::from_nanos(ns)));
            let _ = w;
        }
        self.steps += 1;
        #[cfg(feature = "otel")]
        if let Some(t) = tang_otel::tracer() {
            use tang_otel::{Context, KeyValue, TraceContextExt as _, Tracer as _};
            let parent = Context::current();
            let cx = parent.with_span(
                t.span_builder("lm.train_step")
                    .with_start_time(wall0)
                    .with_attributes(vec![KeyValue::new("lm.step", step as i64)])
                    .start_with_context(t, &parent),
            );
            for (i, a, b) in spans {
                let k = &prog.program.kernels[i];
                tang_otel::span_at(
                    "lm.kernel",
                    &cx,
                    a,
                    b,
                    vec![
                        KeyValue::new("lm.kernel", i as i64),
                        KeyValue::new("lm.kernel.shape", format!("{:?}", self.shapes[i].0)),
                        KeyValue::new("lm.kernel.kind", kernel_kind(&self.shapes[i].0, &self.shapes[i].1)),
                        KeyValue::new("lm.kernel.points", k.points as i64),
                    ],
                );
            }
            cx.span().end_with_timestamp(std::time::SystemTime::now());
        }
        let _ = (wall0, step);
    }

    fn write(&self, prog: &Program) {
        let ms = |ns: u64, n: usize| ns as f64 * 1e-6 / n.max(1) as f64;
        let mut rows: Vec<String> = Vec::new();
        for (i, k) in prog.program.kernels.iter().enumerate() {
            let (out, reads) = &self.shapes[i];
            rows.push(format!(
                "{{\"kernel\": {i}, \"kind\": \"{}\", \"shape\": \"{out:?}\", \"reads\": \"{reads:?}\", \"points\": {}, \"ms\": {:.5}}}",
                kernel_kind(out, reads),
                k.points,
                ms(self.kernel_ns[i], self.steps)
            ));
        }
        let phases: Vec<String> = self
            .phase_ns
            .iter()
            .map(|(k, v)| format!("\"{k}\": {:.5}", ms(*v, self.steps)))
            .collect();
        let json = format!(
            "{{\"tag\": \"{}\", \"profiled_steps\": {}, \"plain_step_ms\": {:.4}, \"kernel_sum_ms\": {:.4}, \"phases_ms\": {{{}}},\n\"kernels\": [\n{}\n]}}\n",
            std::env::var("LM_TAG").unwrap_or_default(),
            self.steps,
            ms(self.plain_ns, self.plain_steps),
            ms(self.kernel_ns.iter().sum(), self.steps),
            phases.join(", "),
            rows.join(",\n")
        );
        let path = format!(
            "{}/profile_{}.json",
            std::env::var("LM_OUT").unwrap_or_else(|_| ".".into()),
            std::env::var("LM_TAG").unwrap_or_default()
        );
        std::fs::write(&path, json).expect("profile");
        println!("profile: {} steps -> {path}", self.steps);
        // `LM_KDUMP = dir`: sources of the 12 slowest kernels
        if let Ok(dir) = std::env::var("LM_KDUMP") {
            let mut idx: Vec<usize> = (0..self.kernel_ns.len()).collect();
            idx.sort_by_key(|&i| std::cmp::Reverse(self.kernel_ns[i]));
            for &i in idx.iter().take(12) {
                let head = format!(
                    "// kernel {i}: {:.3} ms, out {:?}, reads {:?}, points {}, count {}, workgroup {}\n",
                    ms(self.kernel_ns[i], self.steps),
                    self.shapes[i].0,
                    self.shapes[i].1,
                    prog.program.kernels[i].points,
                    prog.program.kernels[i].count,
                    prog.program.kernels[i].workgroup_size
                );
                std::fs::write(format!("{dir}/k{i}.cu"), head + &prog.program.kernels[i].source).unwrap();
            }
        }
        #[cfg(feature = "otel")]
        tang_otel::flush();
    }
}

/// What a kernel is, from its output and input shapes (`[b, t, …]`).
fn kernel_kind(out: &[usize], reads: &[Vec<usize>]) -> &'static str {
    let ctx: usize = env_or("LM_CTX", 128);
    let batch: usize = env_or("LM_BATCH", 16);
    let ffh: usize = env_or("LM_FF_HIDDEN", 0);
    let dim: usize = env_or("LM_DIM", 0);
    let wide = |s: &[usize]| s.len() >= 3 && (s.contains(&ffh) || (ffh == 0 && s.contains(&(2 * dim))));
    let vocab = |s: &[usize]| s.len() == 3 && s[2] == 256 && dim != 256;
    let pair = |s: &[usize]| s.iter().filter(|&&d| d == ctx).count() >= 2;
    let per_token = |s: &[usize]| s.len() >= 2 && s[0] == batch && s[1] == ctx;
    let square = |s: &[usize]| s.len() == 5 && s[3] == s[4];
    if pair(out) {
        "attention: pair scores and weights [.., t, t]"
    } else if reads.iter().any(|r| pair(r)) {
        "attention: reads of the pair tensors"
    } else if square(out) || reads.iter().any(|r| square(r)) {
        "frames and rotors [b, t, f, n, n]"
    } else if per_token(out) && (wide(out) || reads.iter().any(|r| per_token(r) && wide(r))) {
        "feed-forward (hidden width)"
    } else if per_token(out) && (vocab(out) || reads.iter().any(|r| vocab(r))) {
        "output head and loss"
    } else if !out.contains(&ctx) && out.first() != Some(&batch) {
        if reads.iter().any(|r| per_token(r)) {
            "weight gradients (reduce over b, t)"
        } else {
            "optimizer (Adam on weights)"
        }
    } else if out.len() == 3 {
        "token vectors [b, t, d] (maps, feed-forward, head)"
    } else if out.len() == 4 {
        "fiber vectors [b, t, f, n]"
    } else {
        "per-token scalars and other"
    }
}

fn train(cfg: &Cfg) {
    let path = std::env::var("LM_CORPUS")
        .unwrap_or_else(|_| "/mnt/data/scratch/text/enwik8/enwik8".into());
    // `LM_TOKENS=dir`: token shards in place of the bytes (tokens.rs)
    let toks = tokens::Tokens::from_env();
    // `LM_CHAT=dir`: the chat stage, loss on the assistant's tokens (chat.rs)
    let chat = chat::Chat::from_env(toks.as_ref());
    let corpus = if toks.is_some() { Vec::new() } else { std::fs::read(&path).unwrap() };
    // enwik8 standard split: 90M train, 5M validation, 5M test (bytes)
    let (a, b) = if corpus.len() == 100_000_000 {
        (90_000_000, 95_000_000)
    } else {
        (corpus.len() * 90 / 100, corpus.len() * 95 / 100)
    };
    let (train, val, test) = (&corpus[..a], &corpus[a..b], &corpus[b..]);
    // `LM_EXTRA=path`: more training bytes after the train split, from
    // byte `LM_EXTRA_SKIP` of that file (enwik9 past its first 100M, which
    // are enwik8: validation and test stay enwik8's)
    let extra_train: Option<Vec<u8>> = std::env::var("LM_EXTRA").ok().map(|p| {
        let more = std::fs::read(p).unwrap();
        let skip: usize = env_or("LM_EXTRA_SKIP", 0);
        let mut all = train.to_vec();
        all.extend_from_slice(&more[skip.min(more.len())..]);
        println!("train bytes: {} ({} extra)", all.len(), all.len() - train.len());
        all
    });
    let train: &[u8] = extra_train.as_deref().unwrap_or(train);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 8);
    let ctx: usize = env_or("LM_CTX", 64);
    let lr: f64 = env_or("LM_LR", 0.003);
    let log: usize = env_or("LM_LOG", 200);
    let warmup: usize = env_or("LM_WARMUP", 0);
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let init = cfg.init();
    // `LM_TRAIN_EXACT=1`: the first step's loss on the device against the f64
    // interpreter (from the `LM_LOAD` weights when given), then stop
    let train_exact = std::env::var("LM_TRAIN_EXACT").is_ok();
    // `LM_INIT=path`: start training from weights written by `LM_SAVE`
    // `LM_RESUME=path`: continue a run from its last checkpoint (ckpt.rs)
    let resume = ckpt::Resume::from_env(&init.iter().map(|p| p.len()).collect::<Vec<_>>());
    let start = resume.as_ref().map_or(0, |r| r.step);
    let every = ckpt::Every::from_env();
    let from = std::env::var("LM_RESUME").or_else(|_| std::env::var("LM_INIT"));
    let init = match from.clone().or_else(|_| std::env::var("LM_LOAD")) {
        Ok(p) if train_exact || from.is_ok() => {
            let bytes = std::fs::read(p).unwrap();
            let mut vals = bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64);
            init.iter().map(|v| vals.by_ref().take(v.len()).collect()).collect()
        }
        _ => init,
    };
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
    let mask_in = chat.as_ref().map(|_| input(&prog, lm.mask.unwrap()));
    let mut mask = vec![0.0f32; batch * ctx];
    let settle_in = lm.settle_count.map(|t| input(&prog, t));
    // settle rounds come from their own generator: data order stays the same as every other model's
    let settle_c = ir::settle_cfg();
    let mut settle_rng = Rng::new(5000 + cfg.seed + 7919 * start as u64);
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

    if let Some(r) = &resume {
        assert!(start <= steps, "checkpoint at step {start}, LM_STEPS {steps}");
        for (i, s) in step.states.iter().enumerate() {
            prog.write(&rt, input(&prog, s.m), &r.m[i]);
            prog.write(&rt, input(&prog, s.v), &r.v[i]);
        }
    }
    let prof_n: usize = env_or("LM_PROFILE", 0);
    let prof_at: usize = env_or("LM_PROFILE_AT", 20);
    let mut prof = (prof_n > 0).then(|| Profile {
        shapes: KSHAPES.with(|k| k.borrow().clone()),
        kernel_ns: vec![0; prog.program.kernels.len()],
        phase_ns: Default::default(),
        steps: 0,
        plain_ns: 0,
        plain_steps: 0,
    });
    #[cfg(feature = "otel")]
    let _otel = (prof_n > 0).then(|| tang_bench::otel_init("spin4_v2")).flatten();
    // a resumed run draws from a generator of its own: no window replayed
    let mut rng = Rng::new(900 + cfg.seed + 7919 * start as u64);
    let fixed_batch = std::env::var("LM_FIXED_BATCH").is_ok();
    let t0 = Instant::now();
    let mut running = 0.0f64;
    // steps in `running`: fewer than `log` in a resumed run's first line
    let mut logged = start;
    let (mut x, mut y) = (vec![0.0f32; batch * ctx], vec![0.0f32; batch * ctx]);
    let mut stop = vec![0.0f32; batch];
    for s in start..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let warm = if warmup > 0 {
            ((s + 1) as f64 / warmup as f64).min(1.0)
        } else {
            1.0
        };
        let lr_t = lr * (0.05 + 0.95 * cos) * warm;
        if fixed_batch {
            // `LM_FIXED_BATCH=1`: the same windows every step (can it memorize?)
            rng = Rng::new(900 + cfg.seed);
        }
        let profiled = prof.is_some() && s >= prof_at && s < prof_at + prof_n;
        let tp = Instant::now();
        for b in 0..batch {
            let (wx, wy) = match (&chat, &toks) {
                (Some(c), Some(t)) => {
                    let (wx, wy, wm) = c.window(t, &mut rng, ctx);
                    mask[b * ctx..(b + 1) * ctx].copy_from_slice(&wm);
                    (wx, wy)
                }
                (_, Some(t)) => t.window(&mut rng, ctx),
                _ => lm_window(train, &mut rng, ctx),
            };
            // the CPU run draws one number per sample (its pass count, if random)
            let r = rng.next_u64() >> 33;
            stop[b] = if v2_pre() > 0 {
                (r % (v2_pre() as u64 + 1)) as f32
            } else {
                (1 + r % passes.max(1) as u64) as f32
            };
            x[b * ctx..(b + 1) * ctx].copy_from_slice(&wx);
            y[b * ctx..(b + 1) * ctx].copy_from_slice(&wy);
        }
        if let Some(p) = prof.as_mut().filter(|_| profiled) {
            p.phase("host: build the batch", tp);
        }
        let tp = Instant::now();
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
        if let Some(m) = mask_in {
            prog.write(&rt, m, &mask);
        }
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
        let graph = graph_on() && !train_exact;
        match prof.as_mut() {
            Some(p) if profiled => {
                rt.sync();
                p.phase("host: upload batch and step inputs", tp);
                p.run(&rt, &prog, s);
            }
            Some(p) if s >= 5 && s < prof_at => {
                // plain steps for comparison: all kernels queued at once
                rt.sync();
                if graph && !prog.has_graph() {
                    prog.capture(&rt);
                }
                let t = Instant::now();
                prog.run(&rt);
                rt.sync();
                p.plain_ns += t.elapsed().as_nanos() as u64;
                p.plain_steps += 1;
            }
            _ => {
                if graph && !prog.has_graph() {
                    prog.capture(&rt);
                }
                prog.run(&rt)
            }
        }
        let tp = Instant::now();
        if train_exact {
            let mut ins = inputs.clone();
            ins[input_index(&lm.graph, lm.tokens)] = to_f64(&x);
            ins[input_index(&lm.graph, lm.targets)] = to_f64(&y);
            if let Some(c) = lm.pass_count {
                ins[input_index(&lm.graph, c)] = to_f64(&stop);
            }
            ins[input_index(&lm.graph, step.hyper)] = vec![1.0, 1.0, 0.0];
            let want = lm.graph.eval(&ins, &[lm.loss])[0][0] / batch as f64;
            let got = prog.read(&rt, couts[0])[0] as f64 / batch as f64;
            println!("train exact: interpreter {:.4} bpc, cuda {:.4} bpc, stops {:?}", want / std::f64::consts::LN_2, got / std::f64::consts::LN_2, stop);
            return;
        }
        running += prog.read(&rt, couts[0])[0] as f64 / batch as f64;
        for &(old, new) in &swaps {
            prog.swap(old, new);
        }
        if let Some(p) = prof.as_mut().filter(|_| profiled) {
            p.phase("host: read the loss, swap weights", tp);
            if s + 1 == prof_at + prof_n {
                p.write(&prog);
            }
        }
        let log = if (s + 1) % log == 0 { s + 1 - std::mem::replace(&mut logged, s + 1) } else { 0 };
        if let Some(c) = chat.as_ref().filter(|_| log > 0) {
            c.log(s + 1, running * (batch * ctx) as f64, log * batch, ctx, t0.elapsed().as_secs_f64());
            running = 0.0;
        } else if let Some(t) = toks.as_ref().filter(|_| log > 0) {
            t.log(s + 1, running / log as f64, log * batch * ctx, t0.elapsed().as_secs_f64());
            running = 0.0;
        } else if log > 0 {
            println!(
                "step {} train_bpc {:.3} elapsed {:.0}s",
                s + 1,
                running / log as f64 / std::f64::consts::LN_2,
                t0.elapsed().as_secs_f64()
            );
            running = 0.0;
        }
        if every.save_due(s + 1, steps) {
            let read = |pick: fn(&tang_bench::ir_model::ParamState) -> TensorId| -> Vec<Vec<f32>> {
                step.states.iter().map(|s| prog.read(&rt, input(&prog, pick(s)))).collect()
            };
            every.save(cfg, s + 1, &read(|s| s.p), &read(|s| s.m), &read(|s| s.v));
        }
        if let Some(t) = toks.as_ref().filter(|_| every.eval_due(s + 1, steps)) {
            let params: Vec<Vec<f64>> =
                step.states.iter().map(|s| to_f64(&prog.read(&rt, input(&prog, s.p)))).collect();
            every.eval(&rt, cfg, &params, chat.as_ref(), t, ctx, s + 1);
        }
    }
    rt.sync();
    let train_seconds = t0.elapsed().as_secs_f64();
    let rate = (steps - start) as f64 / train_seconds;
    let steps_run = steps - start;
    println!("trained {steps_run} steps in {train_seconds:.1}s: {rate:.1} steps/s");
    if std::env::var("LM_TRAIN_ONLY").is_ok() {
        return;
    }

    let params: Vec<Vec<f64>> = step
        .states
        .iter()
        .map(|s| to_f64(&prog.read(&rt, input(&prog, s.p))))
        .collect();
    drop(prog);
    let params = match std::env::var("LM_LOAD") {
        // weights written by `LM_SAVE`, in place of the trained ones
        Ok(p) => {
            let bytes = std::fs::read(p).unwrap();
            let mut vals = bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64);
            params.iter().map(|v| vals.by_ref().take(v.len()).collect()).collect()
        }
        Err(_) => params,
    };
    if std::env::var("LM_CAUSAL_CHECK").is_ok() {
        // changing the tokens from position p on must leave every earlier
        // position's loss as it was
        let windows = tiles(val, 16 * ctx, ctx);
        let base = eval_outs(&rt, cfg, &params, &windows, windows.len(), |lm| vec![lm.nll]).remove(0);
        let mut worst_before = 0.0f64;
        let mut least_after = f64::MAX;
        for p in [1usize, ctx / 4, ctx / 2, ctx - 1] {
            let mut w2 = windows.clone();
            for (x, y) in w2.iter_mut() {
                for i in p..ctx {
                    x[i] = ((x[i] as usize * 7 + 13 + i) % vocab()) as f32;
                }
                // the target of position p − 1 is token p: keep targets, they do not enter the state
                let _ = y;
            }
            let got = eval_outs(&rt, cfg, &params, &w2, w2.len(), |lm| vec![lm.nll]).remove(0);
            let (mut before, mut after) = (0.0f64, 0.0f64);
            for (g, b) in got.iter().zip(&base) {
                for i in 0..ctx {
                    let d = (g[i] as f64 - b[i] as f64).abs();
                    if i < p { before = before.max(d) } else { after = after.max(d) }
                }
            }
            println!("causal: tokens changed from {p}: worst change before {before:.3e}, largest change from there on {after:.3e}");
            worst_before = worst_before.max(before);
            least_after = least_after.min(after);
        }
        let out = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/v2".into());
        std::fs::write(
            format!("{out}/causal_{tag}.json"),
            format!("{{\"worst_change_before\": {worst_before:.3e}, \"least_change_after\": {least_after:.3e}}}\n"),
        )
        .unwrap();
        return;
    }
    if std::env::var("LM_DECAY_REPORT").is_ok() {
        // how far each fiber's attention looks: its mean recency step s per
        // token on validation text, and the half-life ln2/s in tokens
        let bytes: usize = env_or("LM_VAL_BYTES", 1_000_000);
        let batch: usize = env_or("LM_EVAL_BATCH", 16);
        let windows = tiles(val, bytes, ctx);
        let res = eval_outs(&rt, cfg, &params, &windows, batch, |lm| lm.decay_steps.clone());
        let f = cfg.fibers;
        let mut json = String::from("{\"blocks\": [\n");
        for (bi, rows) in res.iter().enumerate() {
            let mut sum = vec![0.0f64; f];
            let mut cnt = 0usize;
            for w in rows {
                for (i, &v) in w.iter().enumerate() {
                    sum[i % f] += v as f64;
                }
                cnt += w.len() / f;
            }
            let hl: Vec<String> = sum
                .iter()
                .map(|s| format!("{:.1}", std::f64::consts::LN_2 / (s / cnt as f64).max(1e-12)))
                .collect();
            println!("block {bi}: half-life per fiber (tokens) {}", hl.join(" "));
            json.push_str(&format!("  [{}]{}\n", hl.join(", "), if bi + 1 == res.len() { "" } else { "," }));
        }
        json.push_str("]}\n");
        std::fs::write(format!("{}/decay_report_{tag}.json", std::env::var("LM_OUT").unwrap_or_else(|_| ".".into())), json).unwrap();
        return;
    }
    if std::env::var("LM_HALT_REPORT").is_ok() {
        halt_report(&rt, cfg, &params, val, ctx, &tag);
        return;
    }
    let residual = cfg.ns_residual(&params);
    if let Ok(p) = std::env::var("LM_SAVE") {
        // weights as little-endian f32, in `cfg.init()` order
        let bytes: Vec<u8> = params.iter().flatten().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        std::fs::write(&p, bytes).unwrap();
        ir::generate::write_settings(cfg, &p, n_params);
    }
    let mut cols = vec![("train_seconds".to_string(), train_seconds)];
    cols.push(("steps_per_second".into(), rate));
    cols.push(("ns_residual".into(), residual));
    let t_eval = Instant::now();
    let mut evals = Vec::new();
    let val_bytes: usize = env_or("LM_VAL_BYTES", 1_000_000);
    match (&chat, &toks) {
        (Some(c), Some(t)) => evals.extend(c.score(&rt, cfg, &params, t, ctx)),
        (_, Some(t)) => evals.extend(t.score(&rt, cfg, &params, ctx)),
        _ => evals.extend(score_split(&rt, cfg, &params, "val", val, val_bytes, ctx)),
    }
    let test_bytes: usize = env_or("LM_TEST_BYTES", 0);
    if test_bytes > 0 && toks.is_none() {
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
        "{{\"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"heads\": {}, \"loop\": {}, \"loop_rand\": {}, \"hybrid\": {}, \"settle\": \"{}\", \"rope_base\": {}, \"final_norm\": {}, \"loop_e0\": {}, \"v2\": \"{}\", \"params\": {n_params}, \"seed\": {}, \"lr\": {lr}, \"steps\": {steps}, \"batch\": {batch}, \"ctx\": {ctx}, \"val_bytes\": {val_bytes}, \"test_bytes\": {test_bytes}, {}}}",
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
        if ir::core_mode() {
            format!("core pre{} bptt{} ff{} omap{} anc{} qk{} vmap{} route{} window{} fmem{}", v2_pre(), env_or("LM_BPTT", 2usize), env_or("LM_FF", 0usize), env_or("LM_OMAP", 0usize), env_or("LM_ANC", 0usize), env_or("LM_QK", 0usize), env_or("LM_VMAP", 0usize), env_or("LM_ROUTE", 0usize), env_or("LM_WINDOW", 0usize), env_or("LM_FMEM", 0usize))
        } else {
            String::new()
        },
        cfg.seed,
        cols_s.join(", ")
    );
    println!("{row}");
    let dir = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/v2".into());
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
    if name == "val" || !ir::core_mode() {
        list.extend(rounds.iter().filter(|r| **r != default_r));
    }
    for r in list {
        std::env::set_var("LM_LOOP", r.to_string());
        let sfx = if r == default_r { String::new() } else { format!("_r{r}") };
        let exact: usize = env_or("LM_EXACT", 0);
        let (nll, ex) = eval_windows(rt, cfg, params, &short, cfg.passes, eval_batch.min(short.len()), exact);
        if let Some((mean, worst)) = ex {
            let got: f64 = nll.iter().take(exact).flatten().map(|&v| v as f64).sum::<f64>() / (exact.min(nll.len()) * ctx) as f64;
            println!("exact {name}{sfx}: interpreter {:.4} bpc, cuda {:.4} bpc on the same windows, worst |diff| {worst:.3e} nats", bits(mean), bits(got));
        }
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

/// `memcheck`: the far memory by itself, no training. Recall (cosine of
/// the read value with the written one) against how many pairs were
/// written, for random and for orthogonal unit keys, at two write
/// strengths, with overwriting and with forgetting; the device against the
/// f64 interpreter. Written to `$LM_OUT/memcheck.json`.
fn memcheck() {
    let rt = cuda();
    let n = 16usize;
    let mut rng = Rng::new(20261230);
    let mut unit = |n: usize| -> Vec<f64> {
        let v: Vec<f64> = (0..n).map(|_| rng.normal() as f64).collect();
        let l = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter().map(|x| x / l).collect()
    };
    let cos = |a: &[f64], b: &[f64]| {
        let d: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let (la, lb) = (a.iter().map(|x| x * x).sum::<f64>().sqrt(), b.iter().map(|x| x * x).sum::<f64>().sqrt());
        d / (la * lb).max(1e-30)
    };
    // (name, keys, values, beta, alpha) -> (recall rows, device worst diff)
    let mut run = |keys: &[Vec<f64>], vals: &[Vec<f64>], beta: f64, alpha: Option<f64>| -> (Vec<Vec<f64>>, f64) {
        let t = keys.len();
        let (g, ins, state, recall) = ir::mem_probe(t, n, alpha.is_some());
        let mut set: Vec<(TensorId, Vec<f64>)> = vec![
            (ins[0], keys.concat()),
            (ins[1], vals.concat()),
            (ins[2], vec![beta; t]),
        ];
        if let Some(a) = alpha {
            set.push((ins[3], vec![a; t]));
        }
        let inputs = inputs_of(&g, &set);
        let want = g.eval(&inputs, &[recall, state]);
        let (prog, couts) = compile(&rt, &g, &[recall, state], &[], &inputs);
        prog.run(&rt);
        let got = to_f64(&prog.read(&rt, couts[0]));
        let diff = max_abs_diff(&got, &want[0]);
        (want[0].chunks(n).map(|r| r.to_vec()).collect(), diff)
    };
    let mut json = String::from("{\n  \"key_dim\": 16,\n  \"rows\": [\n");
    let mut worst_dev = 0.0f64;
    let mut row = |json: &mut String, name: &str, pairs: usize, all: f64, newest: f64, oldest: f64| {
        println!("{name:<34} pairs {pairs:>4}: recall cosine mean {all:.4}, newest 4 {newest:.4}, oldest 4 {oldest:.4}");
        json.push_str(&format!(
            "    {{\"case\": \"{name}\", \"pairs\": {pairs}, \"cos_mean\": {all:.5}, \"cos_newest4\": {newest:.5}, \"cos_oldest4\": {oldest:.5}}},\n"
        ));
    };
    let stats = |rec: &[Vec<f64>], vals: &[Vec<f64>]| {
        let c: Vec<f64> = rec.iter().zip(vals).map(|(r, v)| cos(r, v)).collect();
        let m = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        let k = c.len().min(4);
        (m(&c), m(&c[c.len() - k..]), m(&c[..k]))
    };
    for &(beta, alpha, name) in &[
        (1.0, None, "random keys, full write"),
        (0.5, None, "random keys, half write"),
        (1.0, Some(0.95), "random keys, forget 5% per step"),
    ] {
        for pairs in [1usize, 4, 8, 16, 24, 32, 64, 128] {
            let keys: Vec<Vec<f64>> = (0..pairs).map(|_| unit(n)).collect();
            let vals: Vec<Vec<f64>> = (0..pairs).map(|_| unit(n)).collect();
            let (rec, d) = run(&keys, &vals, beta, alpha);
            worst_dev = worst_dev.max(d);
            let (a, nw, od) = stats(&rec, &vals);
            row(&mut json, name, pairs, a, nw, od);
        }
    }
    // orthonormal keys: Gram-Schmidt of random ones
    for pairs in [4usize, 8, 16] {
        let mut keys: Vec<Vec<f64>> = Vec::new();
        while keys.len() < pairs {
            let mut k = unit(n);
            for q in &keys {
                let d: f64 = k.iter().zip(q).map(|(x, y)| x * y).sum();
                for (x, y) in k.iter_mut().zip(q) {
                    *x -= d * y;
                }
            }
            let l = k.iter().map(|x| x * x).sum::<f64>().sqrt();
            keys.push(k.iter().map(|x| x / l).collect());
        }
        let vals: Vec<Vec<f64>> = (0..pairs).map(|_| unit(n)).collect();
        let (rec, d) = run(&keys, &vals, 1.0, None);
        worst_dev = worst_dev.max(d);
        let (a, nw, od) = stats(&rec, &vals);
        row(&mut json, "orthogonal keys, full write", pairs, a, nw, od);
    }
    // overwrite: the same key written twice reads back the second value
    let k = unit(n);
    let (v1, v2) = (unit(n), unit(n));
    let (rec, d) = run(&[k.clone(), k.clone()], &[v1.clone(), v2.clone()], 1.0, None);
    worst_dev = worst_dev.max(d);
    let (c_new, c_old) = (cos(&rec[1], &v2), cos(&rec[1], &v1));
    println!("overwrite: read gives the second value with cosine {c_new:.6} (first value: {c_old:.4})");
    println!("device vs interpreter, worst recall difference {worst_dev:.3e}");
    json.push_str(&format!(
        "    {{\"case\": \"overwrite\", \"cos_second\": {c_new:.6}, \"cos_first\": {c_old:.5}}}\n  ],\n  \"device_worst_diff\": {worst_dev:.3e}\n}}\n"
    ));
    let out = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/v2".into());
    std::fs::write(format!("{out}/memcheck.json"), json).unwrap();
}

fn main() {
    // a checkpoint's settings file fills in the `LM_*` variables not set
    ir::generate::apply_settings();
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "ngram") {
        return ngram::run();
    }
    if std::env::var("TASK").is_ok() {
        return tasks::run_task(cfg);
    }
    if args.iter().any(|a| a == "memcheck") {
        return memcheck();
    }
    if args.iter().any(|a| a == "gen") {
        return ir::generate::run(&cfg);
    }
    if args.iter().any(|a| a == "check") {
        return tasks::check(&cfg);
    }
    match args.iter().position(|a| a == "parity") {
        Some(i) => parity(&cfg, args.get(i + 1).expect("parity <dump file>")),
        None => train(&cfg),
    }
}
