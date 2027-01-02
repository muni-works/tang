//! The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `/tmp/opencode/threads2/code/lmgpu_<tag>_<seed>.json`.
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
mod tasks;
use ir::{input_index, lm_forward, lm_train, ns_residual, spin_extras, Arch, Init, LmDims, LmGraph, SpinOpts};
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

fn out_dir() -> String {
    std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/settle".into())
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
    vocab: usize,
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
            vocab: VOCAB,
        }
    }

    fn spin(&self) -> bool {
        self.model == "spin"
    }

    /// `LM_MODEL=ptr`: [`Arch::Ptr`] (`LM_DOUBLE`, `LM_CLEANUP`).
    fn ptr(&self) -> bool {
        self.model == "ptr"
    }

    /// `LM_MODEL=bind`: [`Arch::Bind`] (Item B: Spin rotational binding + cleanup).
    fn bind(&self) -> bool {
        self.model == "bind"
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
            damp: env_or("LM_DAMP", 0) == 1,
            dtk: env_or("LM_DTK", 0) == 1,
            damp_from: env_or("LM_DAMP_FROM", 1.0),
            damp_pow: env_or("LM_DAMP_POW", 1.0),
            ll: env_or("LM_LL", 0.0),
            settle: env_or("LM_SETTLE", 0) == 1,
            settle_prec: env_or("LM_SETTLE_PREC", 0) == 1,
            settle_in: env_or("LM_SETTLE_IN", 1),
            settle_in_init: env_or("LM_SETTLE_IN_INIT", 0.5),
            settle_post: env_or("LM_SETTLE_POST", 0) == 1,
            settle_dt: env_or("LM_SETTLE_DT", 1.0),
            diag: false,
            deep: 0,
            settle_jump: env_or("LM_SETTLE_JUMP", 0) == 1,
            settle_kref: env_or("LM_SETTLE_KREF", 0) == 1,
            settle_full: env_or("LM_SETTLE_FULL", 0) == 1,
            settle_last: env_or("LM_SETTLE_LAST", 0) == 1,
            halt_step: env_or("LM_HALT_STEP", 0) == 1,
            still: env_or("LM_STILL", 0.0),
            settle_bound: env_or("LM_SETTLE_BOUND", 0) == 1,
            qmask: None,
        }
    }

    /// `LM_MODEL=rope LM_LOOP=1`: the transformer stack applied `LM_PASSES`
    /// (or, in training, a random `LM_RP_MIN..=LM_RAND_PASSES`) times with shared weights.
    fn looped(&self) -> bool {
        self.model == "rope" && env_or("LM_LOOP", 0) == 1
    }

    /// The model has a repeat count (`passes`) that can change at test time.
    fn repeats(&self) -> bool {
        (self.spin() && self.opts().untie == 0) || self.looped() || self.ptr() || self.bind()
    }

    /// [`Cfg::dims`] with per-window stop and, for the settling core, diagnostics and halting.
    fn dims_eval(&self, batch: usize, seq: usize, passes: usize) -> LmDims {
        let mut dm = self.dims(batch, seq, passes, true);
        if let Arch::Spin { opts, .. } = &mut dm.arch {
            opts.diag = opts.settle;
        }
        dm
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
            12 + 3 * self.frame() as usize
        }
    }

    /// Passes of the training graph, and whether each window stops on its own.
    fn train_passes(&self) -> (usize, bool) {
        if (self.spin() || self.looped() || self.ptr() || self.bind()) && self.rand_passes > 0 {
            (self.rand_passes, true)
        } else {
            (self.passes, false)
        }
    }

    fn dims(&self, batch: usize, seq: usize, passes: usize, per_window: bool) -> LmDims {
        // deep supervision: only in a training graph with a fixed repeat count
        let deep: usize = if per_window { 0 } else { env_or("LM_DEEP", 0) };
        let arch = if self.spin() {
            let mut o = self.opts();
            o.deep = if o.untie == 0 { deep } else { 0 };
            Arch::Spin {
                fibers: self.fibers,
                passes,
                reflections: self.reflections(),
                ns_steps: self.ns,
                per_window,
                qk: self.qk(),
                opts: o,
            }
        } else if self.ptr() {
            Arch::Ptr {
                passes,
                per_window,
                double: env_or("LM_DOUBLE", 0) == 1,
                cleanup: env_or("LM_CLEANUP", 0) == 1,
                deep,
            }
        } else if self.bind() {
            Arch::Bind {
                fibers: self.fibers,
                passes,
                per_window,
                cleanup: env_or("LM_CLEANUP", 1) == 1,
                deep,
            }
        } else if self.frame() {
            Arch::Frame {
                fibers: self.fibers,
                anchor: env_or("LM_ANCHOR", 1) == 1,
                rope: env_or("LM_FRAME_ROPE", 0) == 1,
            }
        } else {
            Arch::Rope {
                loops: if self.looped() { passes } else { 0 },
                per_window: per_window && self.looped(),
                inject: env_or("LM_LOOP_INJ", 0) == 1,
                deep: if self.looped() { deep } else { 0 },
                attr: if self.looped() { env_or("LM_ATTR", 0) } else { 0 },
            }
        };
        LmDims {
            arch,
            vocab: self.vocab,
            d_model: self.dim,
            layers: self.layers,
            batch,
            seq,
            heads: env_or("LM_HEADS", 1),
            loop_fibers: if self.spin() { env_or("LM_LOOP_FIBERS", 0) } else { 0 },
            loop_layers: env_or("LM_LOOP_LAYERS", 255),
            deep_step: deep > 0 && env_or("LM_DEEP_STEP", 0) == 1,
            deep_rw: deep > 0 && env_or("LM_DEEP_RW", 0) == 1,
            pair: env_or("LM_PAIR", 0) == 1,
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
        let mut out = vec![randn(&[self.vocab, d], 200 + self.seed, 0.35)];
        if self.ptr() {
            let s = 100 + self.seed;
            // Parameter::randn is already Xavier-scaled (audit: the old 1/sqrt(d) here scaled it twice)
            let (sd, s2) = (1.0, 1.0);
            out.push(randn(&[2 * d, d], s, sd));
            out.push(randn(&[d, 2 * d], s + 1, s2));
            out.push(randn(&[d, d], s + 2, sd));
            out.push(randn(&[d, d], s + 3, sd));
            if env_or("LM_DOUBLE", 0) != 1 {
                out.push(randn(&[d, d], s + 4, sd));
            }
            if env_or("LM_CLEANUP", 0) == 1 {
                out.push(randn(&[self.vocab, d], s + 5, 1.0));
            }
            out.push(vec![8f64.ln(), 8f64.ln()]);
        }
        if self.bind() {
            let s = 100 + self.seed;
            let f = self.fibers.max(1);
            let n = d / f;
            for i in 0..4 {
                out.push(randn(&[f, n, n], s + i, 1.0));
            }
            for _ in 0..4 {
                out.push(vec![0.0; d]);
            }
            out.push(randn(&[d], s + 4, 0.25));
            out.push(vec![0.0]);
            if env_or("LM_CLEANUP", 1) == 1 {
                out.push(randn(&[self.vocab, d], s + 5, 1.0));
                out.push(vec![8f64.ln()]);
            }
        }
        for l in 0..if self.ptr() || self.bind() { 0 } else { self.layers } {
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
            }
        }
        out.push(randn(&[self.vocab, d], 300 + self.seed, 0.35));
        out.push(vec![0.0; self.vocab]);
        if env_or("LM_PAIR", 0) == 1 {
            out.push(randn(&[self.vocab, d], 400 + self.seed, 0.35));
        }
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
    let n_mask = numel(&lm.graph.nodes()[lm.mask.index()].shape);
    set.push((lm.mask, vec![1.0; n_mask]));
    set
}

fn is_open(c: u8) -> bool {
    matches!(c, b'(' | b'{' | b'[')
}

fn is_close(c: u8) -> bool {
    matches!(c, b')' | b'}' | b']')
}

/// For each position holding a closing bracket whose stack top is the
/// matching opener: that opener's index (mismatched closers are ignored).
fn openers(x: &[f32]) -> Vec<Option<usize>> {
    let mut stack: Vec<(usize, u8)> = Vec::new();
    let mut out = vec![None; x.len()];
    for (i, &v) in x.iter().enumerate() {
        let c = v as u8;
        if is_open(c) {
            stack.push((i, c));
        } else if is_close(c) {
            let want = match c {
                b')' => b'(',
                b'}' => b'{',
                _ => b'[',
            };
            if stack.last().is_some_and(|&(_, o)| o == want) {
                out[i] = Some(stack.pop().unwrap().0);
            }
        }
    }
    out
}

/// Pair weights `[batch, t, t]` (row = closer, column = the frame it must
/// return to: the opener's index minus `off`), each `scale / pairs`.
/// `shuffle`: window `b` gets the pair structure of window `b + 1`.
fn pair_weights(x: &[f32], batch: usize, t: usize, off: usize, shuffle: bool, scale: f64) -> (Vec<f32>, usize) {
    let mut p = vec![0.0f32; batch * t * t];
    let mut count = 0usize;
    for b in 0..batch {
        let src = if shuffle { (b + 1) % batch } else { b };
        for (i, o) in openers(&x[src * t..(src + 1) * t]).iter().enumerate() {
            if let Some(j) = o {
                if *j >= off {
                    p[(b * t + i) * t + (j - off)] = 1.0;
                    count += 1;
                }
            }
        }
    }
    let w = (scale / count.max(1) as f64) as f32;
    p.iter_mut().for_each(|v| *v *= w);
    (p, count)
}

/// Sums of nll (nats) and counts over positions `from..`: `[closing-bracket
/// target, closing bracket whose opener is in the window, byte after a
/// closing bracket]`.
fn restricted(windows: &[(Vec<f32>, Vec<f32>)], nll: &[Vec<f32>], from: usize) -> [(f64, f64); 3] {
    let mut acc = [(0.0f64, 0.0f64); 3];
    for ((x, y), r) in windows.iter().zip(nll) {
        let mut s = x.clone();
        s.push(*y.last().unwrap());
        let op = openers(&s);
        for p in from..x.len() {
            let v = r[p] as f64;
            if is_close(y[p] as u8) {
                acc[0].0 += v;
                acc[0].1 += 1.0;
                if op[p + 1].is_some() {
                    acc[1].0 += v;
                    acc[1].1 += 1.0;
                }
            }
            if is_close(x[p] as u8) {
                acc[2].0 += v;
                acc[2].1 += 1.0;
            }
        }
    }
    acc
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
    defect: Option<&mut f64>,
) -> (Vec<Vec<f32>>, Option<(f64, f64)>) {
    let seq = windows[0].0.len();
    let lm = lm_forward(&cfg.dims(batch, seq, passes, false));
    let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
    let mut outs = vec![lm.nll];
    let want_loop = defect.is_some() && lm.loop_term.is_some();
    if want_loop {
        outs.push(lm.loop_term.unwrap());
    }
    let (prog, couts) = compile(rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let off: usize = env_or("LM_LOOP_OFF", 1);
    let (mut d_sum, mut d_n) = (0.0f64, 0.0f64);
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
        let mut pair_n = 0;
        if want_loop {
            let (p, c) = pair_weights(&x, batch, seq, off, false, 1.0);
            pair_n = c;
            prog.write(rt, prog.input(input_index(&lm.graph, lm.pairs.unwrap())), &p);
        }
        prog.run(rt);
        let nll = prog.read(rt, couts[0]);
        if want_loop {
            d_sum += prog.read(rt, couts[1])[0] as f64 * pair_n as f64;
            d_n += pair_n as f64;
        }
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
    if let Some(d) = defect {
        *d = d_sum / d_n.max(1.0);
    }
    (out, (ex_n > 0).then(|| (ex_sum / ex_n as f64, ex_worst)))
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
    let warmup: usize = env_or("LM_WARMUP", 0);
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
    let pairs_in = lm.pairs.map(|t| input(&prog, t));
    let lambda: f64 = env_or("LM_LAMBDA", 0.0);
    let loop_off: usize = env_or("LM_LOOP_OFF", 1);
    let loop_shuffle = env_or("LM_LOOP_SHUFFLE", 0) == 1;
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
    let rp_min: u64 = env_or("LM_RP_MIN", 1u64).min(passes.max(1) as u64);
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
            // LM_RP_MIN: random pass counts are uniform in LM_RP_MIN..=passes
            stop[b] = (rp_min + r % (passes.max(1) as u64 + 1 - rp_min)) as f32;
            x[b * ctx..(b + 1) * ctx].copy_from_slice(&wx);
            y[b * ctx..(b + 1) * ctx].copy_from_slice(&wy);
        }
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
        if let Some(count) = count {
            prog.write(&rt, count, &stop);
        }
        if let Some(pi) = pairs_in {
            let (p, _) = pair_weights(&x, batch, ctx, loop_off, loop_shuffle, lambda * batch as f64);
            prog.write(&rt, pi, &p);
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
    // LM_EXACT: windows also scored by the f64 interpreter (default all)
    let n_exact: usize = env_or("LM_EXACT", n_eval);
    let mut defect = f64::NAN;
    let (nll, exact) = eval_windows(&rt, cfg, &params, &short, cfg.passes, 50.min(n_eval), n_exact, Some(&mut defect));
    cols.push((
        "val_bpc".into(),
        bits(nll.iter().map(|r| mean(r)).sum::<f64>() / n_eval as f64),
    ));
    if defect.is_finite() {
        cols.push(("holo_defect".into(), defect));
    }
    let names = ["close", "mclose", "after"];
    for (nm, (sum, cnt)) in names.iter().zip(restricted(&short, &nll, 0)) {
        cols.push((format!("{nm}_bpc"), bits(sum / cnt.max(1.0))));
        cols.push((format!("{nm}_n"), cnt));
    }
    if let Some((m, worst)) = exact {
        let k = n_exact.min(n_eval).div_ceil(50) * 50;
        let cuda_same = nll[..k.min(n_eval)].iter().map(|r| mean(r)).sum::<f64>() / k.min(n_eval) as f64;
        cols.push(("val_bpc_exact".into(), bits(m)));
        cols.push(("val_bpc_cuda_same_windows".into(), bits(cuda_same)));
        cols.push(("eval_worst_diff_nats".into(), worst));
    }
    // Held-out loss on windows 8x the trained length, split by position.
    let n_long = n_eval / 10;
    let long_len: usize = env_or("LM_LONG", 8 * ctx);
    if n_long > 0 {
        let long = windows(78, n_long, long_len);
        let nll = eval_windows(
            &rt,
            cfg,
            &params,
            &long,
            cfg.passes,
            6.min(n_long),
            0,
            None,
        )
        .0;
        for (nm, (sum, cnt)) in names.iter().zip(restricted(&long, &nll, ctx)) {
            cols.push((format!("long_{nm}_bpc"), bits(sum / cnt.max(1.0))));
            cols.push((format!("long_{nm}_n"), cnt));
        }
        let head = nll.iter().map(|r| mean(&r[..ctx])).sum::<f64>() / n_long as f64;
        let tail = nll.iter().map(|r| mean(&r[ctx..])).sum::<f64>() / n_long as f64;
        cols.push(("long_first_ctx_bpc".into(), bits(head)));
        cols.push(("long_beyond_ctx_bpc".into(), bits(tail)));
    }
    let pass_list: Vec<usize> = std::env::var("LM_PASS_EVAL")
        .unwrap_or_default()
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    if cfg.repeats() {
        // more (or fewer) passes at test time than in training (tied passes only)
        for k in pass_list {
            let nll = eval_windows(&rt, cfg, &params, &short[..100.min(n_eval)], k, 50, 0, None).0;
            cols.push((
                format!("val_bpc_p{k}"),
                bits(nll.iter().map(|r| mean(r)).sum::<f64>() / nll.len() as f64),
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
        format!("{}/lmgpu_{tag}_{}.json", out_dir(), cfg.seed),
        row + "\n",
    )
    .unwrap();
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "task") {
        return tasks::run_task(cfg);
    }
    if args.iter().any(|a| a == "fdcheck") {
        return tasks::fd_check(cfg);
    }
    match args.iter().position(|a| a == "parity") {
        Some(i) => parity(&cfg, args.get(i + 1).expect("parity <dump file>")),
        None => train(&cfg),
    }
}
