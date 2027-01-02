//! Irregular-time benchmark for the SpinBlock with per-token steps
//! (thread `sig`): synthetic oscillator mixtures sampled at irregular
//! times, quantised to 32 bins; two heads (next value, generating class).
//! Models: SpinBlock stack or 4-head RoPE transformer, each with
//! `SIG_STEPS=1` (steps: rotor angle scale + attention weight in the
//! SpinBlock; fractional rotary position = cumulative time + attention
//! weight in the transformer) and/or `SIG_FEAT=1` (step as an input
//! feature). `spin_sig verify` checks the graph against the CPU
//! `SpinBlock::forward_with_steps` and the step invariances.
//! Writes `/tmp/opencode/threads/sig/sig_<tag>_<seed>.json`.
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod ir;
use ir::{input_index, lm_forward, lm_train, Arch, LmDims, LmGraph};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::{Shape, Tensor};
use tang_train::{Module, Parameter, Rng, SpinBlock};

const VOCAB: usize = 32;
const CLASSES: usize = 6;
/// Mean sampling gap of the training regime, in signal time units.
const DELTA: f64 = 0.5;

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[derive(Clone)]
struct Cfg {
    model: String,
    dim: usize,
    layers: usize,
    fibers: usize,
    heads: usize,
    passes: usize,
    seed: u64,
    ns: usize,
    /// The model sees the steps structurally.
    steps: bool,
    /// The model sees the steps as an input feature.
    feat: bool,
}

impl Cfg {
    fn from_env() -> Self {
        Self {
            model: std::env::var("SIG_MODEL").unwrap_or_else(|_| "spin".into()),
            dim: env_or("SIG_DIM", 48),
            layers: env_or("SIG_LAYERS", 2),
            fibers: env_or("SIG_FIBERS", 4),
            heads: env_or("SIG_HEADS", 4),
            passes: env_or("SIG_PASSES", 2),
            seed: env_or("SIG_SEED", 1),
            ns: env_or("SIG_NS", 6),
            steps: env_or("SIG_STEPS", 1) == 1,
            feat: env_or("SIG_FEAT", 0) == 1,
        }
    }

    fn spin(&self) -> bool {
        self.model == "spin"
    }

    fn dims(&self, batch: usize, seq: usize) -> LmDims {
        let arch = if self.spin() {
            Arch::Spin {
                fibers: self.fibers,
                passes: self.passes,
                reflections: 4,
                ns_steps: self.ns,
                per_window: false,
                qk: false,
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
            heads: self.heads,
            classes: CLASSES,
            time_feat: self.feat,
        }
    }

    /// Initial weights in graph order.
    fn init(&self) -> Vec<Vec<f64>> {
        let d = self.dim;
        let randn = |shape: &[usize], seed: u64, scale: f64| -> Vec<f64> {
            let p = Parameter::<f64>::randn(Shape::from_slice(shape), seed);
            p.data.data().iter().map(|v| v * scale).collect()
        };
        let mut out = vec![randn(&[VOCAB, d], 200 + self.seed, 0.35)];
        if self.feat {
            out.push(randn(&[2, d], 250 + self.seed, 0.1));
        }
        for l in 0..self.layers {
            let seed = 100 + self.seed + 50 * l as u64;
            if self.spin() {
                let block = SpinBlock::<f64>::new(d, self.fibers, 4, 4, false, seed);
                out.extend(block.parameters().iter().map(|p| p.data.data().to_vec()));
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
            }
        }
        out.push(randn(&[VOCAB, d], 300 + self.seed, 0.35));
        out.push(vec![0.0; VOCAB]);
        out.push(randn(&[CLASSES, d], 400 + self.seed, 0.35));
        out.push(vec![0.0; CLASSES]);
        out
    }
}

// ─── data ───────────────────────────────────────────────────────────────────

/// One sampled signal: token `t` is the quantised value at time `τ_t`,
/// its step `ds_t = (τ_{t+1} − τ_t)/Δ` (how long it is held), its target
/// the quantised value at `τ_{t+1}`.
#[derive(Clone)]
struct Seq {
    tok: Vec<f32>,
    tgt: Vec<f32>,
    ds: Vec<f32>,
    class: usize,
}

const REGIMES: [&str; 9] = [
    "train", "regular", "dense", "sparse", "expo", "bursts", "missing", "split2", "split4",
];

/// `n` sampling gaps in units of Δ.
fn gaps(regime: &str, rng: &mut Rng, n: usize) -> Vec<f64> {
    let jit = |rng: &mut Rng| 0.3 + 1.4 * rng.next_f64();
    match regime {
        // per-sequence rate, log-uniform in [0.7, 1.4], uniform jitter
        "train" => {
            let s = 0.7 * 2f64.powf(rng.next_f64());
            (0..n).map(|_| s * jit(rng)).collect()
        }
        "regular" => vec![1.0; n],
        "dense" => (0..n).map(|_| 0.35 * jit(rng)).collect(),
        "sparse" => (0..n).map(|_| 2.0 * jit(rng)).collect(),
        "expo" => (0..n)
            .map(|_| (-(rng.next_f64().max(1e-12)).ln()).clamp(0.02, 6.0))
            .collect(),
        // three samples 0.1 apart, then a pause
        "bursts" => (0..n)
            .map(|i| if i % 4 == 3 { 2.0 + rng.next_f64() } else { 0.1 })
            .collect(),
        // three stretches of 8 missing samples
        "missing" => {
            let mut g: Vec<f64> = (0..n).map(|_| jit(rng)).collect();
            for _ in 0..3 {
                let at = 8 + ((rng.next_u64() >> 33) as usize) % (n - 10);
                g[at] = 8.0;
            }
            g
        }
        _ => panic!("regime {regime}"),
    }
}

fn make_seq(regime: &str, rng: &mut Rng, n: usize) -> Seq {
    if let Some(k) = regime.strip_prefix("split") {
        // the training regime, every token split into k copies of step ds/k
        let k: usize = k.parse().unwrap();
        let base = make_seq("train", rng, n / k);
        let rep = |v: &[f32], scale: f32| -> Vec<f32> {
            v.iter()
                .flat_map(|&x| std::iter::repeat(x * scale).take(k))
                .collect()
        };
        return Seq {
            tok: rep(&base.tok, 1.0),
            tgt: rep(&base.tgt, 1.0),
            ds: rep(&base.ds, 1.0 / k as f32),
            class: base.class,
        };
    }
    let class = ((rng.next_u64() >> 33) as usize) % CLASSES;
    let omega = [0.6, 0.85, 1.2][class % 3];
    let ratio = [1.5, 2.3][class / 3];
    let (p1, p2) = (
        std::f64::consts::TAU * rng.next_f64(),
        std::f64::consts::TAU * rng.next_f64(),
    );
    let amp = 0.8 + 0.2 * rng.next_f64();
    let g = gaps(regime, rng, n);
    let mut tau = 0.0;
    let mut bins = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let x = amp * ((omega * tau + p1).sin() + 0.5 * (ratio * omega * tau + p2).sin())
            + 0.02 * rng.normal();
        let bin = ((x + 1.6) / 3.2 * VOCAB as f64).floor().clamp(0.0, VOCAB as f64 - 1.0);
        bins.push(bin as f32);
        if i < n {
            tau += g[i] * DELTA;
        }
    }
    Seq {
        tok: bins[..n].to_vec(),
        tgt: bins[1..].to_vec(),
        ds: g.iter().map(|&x| x as f32).collect(),
        class,
    }
}

/// Flat model inputs of a batch: tokens, targets, class targets, steps
/// (ones unless the model sees them), rotary positions (cumulative
/// steps), step feature.
struct Batch {
    tok: Vec<f32>,
    tgt: Vec<f32>,
    cls: Vec<f32>,
    ds: Vec<f32>,
    tpos: Vec<f32>,
    dfeat: Vec<f32>,
}

fn batch_of(cfg: &Cfg, seqs: &[Seq], batch: usize) -> Batch {
    let t = seqs[0].tok.len();
    let mut b = Batch {
        tok: vec![0.0; batch * t],
        tgt: vec![0.0; batch * t],
        cls: vec![0.0; batch * t],
        ds: vec![1.0; batch * t],
        tpos: vec![0.0; batch * t],
        dfeat: vec![1.0; batch * t],
    };
    for (i, s) in seqs.iter().enumerate() {
        let mut pos = 0.0f64;
        for j in 0..t {
            let k = i * t + j;
            b.tok[k] = s.tok[j];
            b.tgt[k] = s.tgt[j];
            b.cls[k] = s.class as f32;
            let step = if cfg.steps { s.ds[j] } else { 1.0 };
            b.ds[k] = step;
            b.tpos[k] = pos as f32;
            pos += step as f64;
            b.dfeat[k] = s.ds[j];
        }
    }
    b
}

/// Program inputs of a graph.
struct Ins {
    tok: TensorId,
    tgt: TensorId,
    cls: Option<TensorId>,
    ds: TensorId,
    tpos: Option<TensorId>,
    dfeat: Option<TensorId>,
}

fn ins_of(cfg: &Cfg, lm: &LmGraph, prog: &Program, with_cls: bool) -> Ins {
    let input = |t: TensorId| prog.input(input_index(&lm.graph, t));
    Ins {
        tok: input(lm.tokens),
        tgt: input(lm.targets),
        cls: with_cls.then(|| input(lm.cls.unwrap().0)),
        ds: input(lm.ds),
        tpos: (!cfg.spin()).then(|| input(lm.tpos)),
        dfeat: cfg.feat.then(|| input(lm.dfeat)),
    }
}

fn write_batch(rt: &Runtime, prog: &Program, ins: &Ins, b: &Batch) {
    prog.write(rt, ins.tok, &b.tok);
    prog.write(rt, ins.tgt, &b.tgt);
    if let Some(t) = ins.cls {
        prog.write(rt, t, &b.cls);
    }
    prog.write(rt, ins.ds, &b.ds);
    if let Some(t) = ins.tpos {
        prog.write(rt, t, &b.tpos);
    }
    if let Some(t) = ins.dfeat {
        prog.write(rt, t, &b.dfeat);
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


fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Block outputs plus the intermediates named in `SIG_BARRIER` (comma
/// list; default: see `DEFAULT_BARRIERS`), kept as materialised tensors.
fn barriers(lm: &LmGraph) -> Vec<TensorId> {
    let names = std::env::var("SIG_BARRIER").unwrap_or_else(|_| DEFAULT_BARRIERS.into());
    let names: Vec<&str> = names.split(',').collect();
    lm.boundaries
        .iter()
        .copied()
        .chain(lm.taps.iter().filter(|t| names.contains(&t.0)).map(|t| t.1))
        .collect()
}
/// Without `r1` (the transformer's post-attention residual) kept as a
/// tensor, the CUDA program of the transformer disagrees with the f64
/// interpreter of the same compiled graph by O(1) (see `verify`).
/// Without `emb` (embedding + step features) kept, the SpinBlock's first
/// kernel fails to compile in nvrtc (undefined buffer in the fused kernel).
const DEFAULT_BARRIERS: &str = "r1,emb";

/// Barriers of the training graph: forward ones plus the block-output gradients.
fn train_barriers(step: &ir::LmTrain) -> Vec<TensorId> {
    barriers(&step.lm)
}

/// Loss and gradients of the training graph: f64 interpreter vs CUDA.
fn check_train(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], seqs: &[Seq]) {
    let (batch, t) = (seqs.len(), seqs[0].tok.len());
    let step = lm_train(&cfg.dims(batch, t), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let b = batch_of(cfg, seqs, batch);
    let mut set = weights_of(lm, params);
    set.push((lm.tokens, to_f64(&b.tok)));
    set.push((lm.targets, to_f64(&b.tgt)));
    set.push((lm.cls.unwrap().0, to_f64(&b.cls)));
    set.push((lm.ds, to_f64(&b.ds)));
    set.push((lm.tpos, to_f64(&b.tpos)));
    set.push((lm.dfeat, to_f64(&b.dfeat)));
    set.push((step.hyper, vec![1.0, 1.0, 0.0]));
    let inputs = inputs_of(&lm.graph, &set);
    let mut outs = vec![lm.loss];
    outs.extend(&step.grads);
    let want = lm.graph.eval(&inputs, &outs);
    let (prog, couts) = compile(rt, &lm.graph, &outs, &train_barriers(&step), &inputs);
    prog.run(rt);
    let got: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(rt, *o))).collect();
    let worst = got[1..]
        .iter()
        .zip(&want[1..])
        .map(|(a, b)| {
            let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
            let den: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
            if den > 1e-12 { num / den } else { num }
        })
        .fold(0.0, f64::max);
    println!(
        "training graph, interpreter(f64) vs CUDA(f32): loss {:.6} vs {:.6}; worst gradient rel err over {} weights {:.3e}",
        want[0][0],
        got[0][0],
        got.len() - 1,
        worst
    );
}

// ─── verification ───────────────────────────────────────────────────────────

/// Logits (and the first block's frames, SpinBlock only) of one batch from
/// the f64 interpreter and from CUDA.
fn run_both(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    seqs: &[Seq],
) -> [(Vec<f64>, Vec<f64>); 2] {
    // batch 1 trips a compiler pass (merge_siblings): run a single sequence twice
    let twice = [seqs[0].clone(), seqs[0].clone()];
    let seqs = if seqs.len() == 1 { &twice[..] } else { seqs };
    let (batch, t) = (seqs.len(), seqs[0].tok.len());
    let lm = lm_forward(&cfg.dims(batch, t));
    let b = batch_of(cfg, seqs, batch);
    let mut set = weights_of(&lm, params);
    set.push((lm.tokens, to_f64(&b.tok)));
    set.push((lm.targets, to_f64(&b.tgt)));
    set.push((lm.cls.unwrap().0, to_f64(&b.cls)));
    set.push((lm.ds, to_f64(&b.ds)));
    set.push((lm.tpos, to_f64(&b.tpos)));
    set.push((lm.dfeat, to_f64(&b.dfeat)));
    let inputs = inputs_of(&lm.graph, &set);
    let mut outs = vec![lm.logits];
    if std::env::var("SIG_NOFRAMES").is_err() {
        outs.extend(lm.frames0);
    }
    let got = lm.graph.eval(&inputs, &outs);
    let interp = (got[0].clone(), got.get(1).cloned().unwrap_or_default());
    if std::env::var("SIG_CHECK_COMPILED").is_ok() {
        let (cg, couts) = compile_with_barriers(&lm.graph, &outs, &lm.boundaries);
        let c = cg.eval(&inputs, &couts);
        println!(
            "  compiled graph on the f64 interpreter vs source graph: {:.3e}",
            max_abs_diff(&c[0], &interp.0)
        );
    }
    let (prog, couts) = compile(rt, &lm.graph, &outs, &barriers(&lm), &inputs);
    prog.run(rt);
    let got: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(rt, *o))).collect();
    if std::env::var("SIG_DEBUG").is_ok() {
        let names: Vec<&str> = lm.taps.iter().map(|t| t.0).collect();
        let tap_ids: Vec<TensorId> = lm.taps.iter().map(|t| t.1).chain(lm.boundaries.iter().copied()).collect();
        let (cg, c2) = compile_with_barriers(&lm.graph, &tap_ids, &lm.boundaries);
        let want = lm.graph.eval(&inputs, &tap_ids);
        let inputs32 = to_f32(&inputs);
        let refs: Vec<&[f32]> = inputs32.iter().map(|v| v.as_slice()).collect();
        let p2 = Program::new(rt, cg.to_cuda_with(&c2, false), &refs);
        p2.run(rt);
        for (i, o) in c2.iter().enumerate() {
            let g = to_f64(&p2.read(rt, *o));
            println!("  {} {i}: interp vs CUDA {:.3e} (max |h| {:.2})", names.get(i).unwrap_or(&"boundary"), max_abs_diff(&g, &want[i]), want[i].iter().fold(0.0f64, |m, x| m.max(x.abs())));
        }
    }
    let gpu = (got[0].clone(), got.get(1).cloned().unwrap_or_default());
    [interp, gpu]
}

/// The CPU model: embedding, `SpinBlock::forward_with_steps` per layer, head.
fn cpu_logits(cfg: &Cfg, params: &[Vec<f64>], s: &Seq) -> Vec<f64> {
    let (d, t) = (cfg.dim, s.tok.len());
    let mut h: Vec<f64> = s
        .tok
        .iter()
        .flat_map(|&k| params[0][k as usize * d..(k as usize + 1) * d].to_vec())
        .collect();
    let ds: Vec<f64> = s.ds.iter().map(|&x| x as f64).collect();
    for l in 0..cfg.layers {
        let mut blk = SpinBlock::<f64>::new(d, cfg.fibers, 4, 4, false, 1);
        blk.num_passes = cfg.passes;
        for (p, v) in blk.parameters_mut().into_iter().zip(&params[1 + 9 * l..]) {
            let shape = p.data.shape().clone();
            p.data = Tensor::new(v.clone(), shape);
        }
        let x = Tensor::new(h, Shape::from_slice(&[t, d]));
        h = blk.forward_with_steps(&x, &ds).data().to_vec();
    }
    let (w, bias) = (&params[1 + 9 * cfg.layers], &params[2 + 9 * cfg.layers]);
    let mut out = vec![0.0; t * VOCAB];
    for i in 0..t {
        for k in 0..VOCAB {
            out[i * VOCAB + k] = bias[k]
                + (0..d).map(|j| h[i * d + j] * w[k * d + j]).sum::<f64>();
        }
    }
    out
}

fn verify(base: &Cfg) {
    let rt = cuda();
    let n: usize = env_or("SIG_VN", 12);
    let mut rng = Rng::new(31);
    let real = Seq {
        tok: (0..n).map(|_| ((rng.next_u64() >> 33) % VOCAB as u64) as f32).collect(),
        tgt: vec![0.0; n],
        ds: (0..n).map(|_| (0.15 + 2.2 * rng.next_f64()) as f32).collect(),
        class: 0,
    };
    for model in ["spin", "rope"] {
        if std::env::var("SIG_VONLY").is_ok_and(|m| m != model) {
            continue;
        }
        let cfg = Cfg {
            model: model.into(),
            dim: env_or("SIG_VDIM", 16),
            layers: 2,
            fibers: 2,
            heads: env_or("SIG_VHEADS", 2),
            steps: env_or("SIG_VSTEPS", 1) == 1,
            feat: false,
            ..base.clone()
        };
        let mut noise = Rng::new(4242);
        let mut params = cfg.init();
        for v in params.iter_mut().flatten() {
            *v += 0.1 * noise.normal();
        }
        println!("== {model}: dim 16, 2 layers, {} passes, weights = init + 0.1·noise", cfg.passes);
        // (1) against the CPU SpinBlock, uneven steps including two zero steps
        if cfg.spin() {
            let mut s = real.clone();
            s.ds[4] = 0.0;
            s.ds[9] = 0.0;
            let want = cpu_logits(&cfg, &params, &s);
            let got = run_both(&rt, &cfg, &params, &[s]);
            println!(
                "CPU forward_with_steps vs graph: logits max abs diff  interpreter(f64) {:.3e}  CUDA(f32) {:.3e}",
                max_abs_diff(&got[0].0, &want),
                max_abs_diff(&got[1].0, &want)
            );
        }
        {
            let mut r2 = Rng::new(77);
            let seqs: Vec<Seq> = (0..2).map(|_| make_seq("train", &mut r2, n)).collect();
            check_train(&rt, &cfg, &params, &seqs);
        }
        // (2) zero-step padding: the same 12 tokens at two layouts among 12 junk tokens of step 0
        let layout = |rng: &mut Rng| -> (Seq, Vec<usize>) {
            let mut slots: Vec<usize> = (0..2 * n).collect();
            for i in (1..2 * n).rev() {
                slots.swap(i, ((rng.next_u64() >> 33) as usize) % (i + 1));
            }
            let mut keep = slots[..n].to_vec();
            keep.sort();
            let mut s = Seq {
                tok: (0..2 * n).map(|_| ((rng.next_u64() >> 33) % VOCAB as u64) as f32).collect(),
                tgt: vec![0.0; 2 * n],
                ds: vec![0.0; 2 * n],
                class: 0,
            };
            for (i, &k) in keep.iter().enumerate() {
                s.tok[k] = real.tok[i];
                s.ds[k] = real.ds[i];
            }
            (s, keep)
        };
        let (a, ka) = layout(&mut rng);
        let (b, kb) = layout(&mut rng);
        let plain = run_both(&rt, &cfg, &params, &[real.clone()]);
        let padded = run_both(&rt, &cfg, &params, &[a, b]);
        println!(
            "interpreter(f64) vs CUDA(f32), same graph: logits max abs diff unpadded {:.3e}, padded {:.3e}",
            max_abs_diff(&plain[0].0, &plain[1].0),
            max_abs_diff(&padded[0].0, &padded[1].0)
        );
        let rows = |v: &[f64], item: usize, keep: &[usize], w: usize, t: usize| -> Vec<f64> {
            keep.iter()
                .flat_map(|&k| v[(item * t + k) * w..(item * t + k + 1) * w].to_vec())
                .collect()
        };
        for (which, i) in [("interpreter(f64)", 0), ("CUDA(f32)", 1)] {
            let pa = rows(&padded[i].0, 0, &ka, VOCAB, 2 * n);
            let pb = rows(&padded[i].0, 1, &kb, VOCAB, 2 * n);
            println!(
                "zero-step padding, {which}: logits at real tokens, padded vs unpadded {:.3e}, layout A vs B {:.3e}",
                max_abs_diff(&pa, &plain[i].0),
                max_abs_diff(&pa, &pb)
            );
        }
        // (3) splitting every token into k copies of step ds/k
        let ks: &[usize] = if n > 16 { &[] } else { &[2, 4, 8, 16] };
        for &k in ks {
            let rep = |v: &[f32], scale: f32| -> Vec<f32> {
                v.iter().flat_map(|&x| std::iter::repeat(x * scale).take(k)).collect()
            };
            let s = Seq {
                tok: rep(&real.tok, 1.0),
                tgt: rep(&real.tgt, 1.0),
                ds: rep(&real.ds, 1.0 / k as f32),
                class: 0,
            };
            let last: Vec<usize> = (0..n).map(|i| i * k + k - 1).collect();
            let got = run_both(&rt, &cfg, &params, &[s]);
            let fw = if cfg.spin() { cfg.dim * cfg.dim / cfg.fibers } else { 0 };
            for (which, i) in [("interpreter(f64)", 0), ("CUDA(f32)", 1)] {
                let lg = rows(&got[i].0, 0, &last, VOCAB, n * k);
                let scale = plain[i].0.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                let fr = if cfg.spin() {
                    format!(
                        "{:.3e}",
                        max_abs_diff(&rows(&got[i].1, 0, &last, fw, n * k), &plain[i].1)
                    )
                } else {
                    "-".into()
                };
                println!(
                    "split k={k}, {which}: frames at last copy vs unsplit {fr}; logits {:.3e} (max |logit| {scale:.2})",
                    max_abs_diff(&lg, &plain[i].0)
                );
            }
        }
    }
}

// ─── training ───────────────────────────────────────────────────────────────

/// Per regime: next-value loss (bits, positions ≥ 16), class accuracy
/// (positions ≥ half), next-value top-1 accuracy.
fn evaluate(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], n_eval: usize) -> Vec<(String, f64)> {
    let batch = 50usize;
    let mut cols = Vec::new();
    for seq in [64usize, 128, 256] {
        let lm = lm_forward(&cfg.dims(batch, seq));
        let (_, cl, _) = lm.cls.unwrap();
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let (prog, couts) = compile(rt, &lm.graph, &[lm.nll, cl, lm.logits], &barriers(&lm), &inputs);
        let ins = ins_of(cfg, &lm, &prog, false);
        for (ri, regime) in REGIMES.iter().enumerate() {
            let k: usize = regime.strip_prefix("split").map_or(1, |k| k.parse().unwrap());
            if seq != 64 * k {
                continue;
            }
            let mut rng = Rng::new(5000 + ri as u64);
            let (mut nll_sum, mut nll_n, mut hit, mut vhit, mut cn) = (0.0f64, 0usize, 0usize, 0usize, 0usize);
            for _ in 0..n_eval / batch {
                let seqs: Vec<Seq> = (0..batch).map(|_| make_seq(regime, &mut rng, seq)).collect();
                write_batch(rt, &prog, &ins, &batch_of(cfg, &seqs, batch));
                prog.run(rt);
                let nll = prog.read(rt, couts[0]);
                let logits = prog.read(rt, couts[1]);
                let vlogits = prog.read(rt, couts[2]);
                let argmax = |r: &[f32]| (0..r.len()).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
                for (i, s) in seqs.iter().enumerate() {
                    for j in 0..seq {
                        // split regimes: only the last copy of each token counts
                        if j % k != k - 1 {
                            continue;
                        }
                        if j >= 16 * k {
                            nll_sum += nll[i * seq + j] as f64;
                            nll_n += 1;
                            let r = &vlogits[(i * seq + j) * VOCAB..(i * seq + j + 1) * VOCAB];
                            vhit += (argmax(r) == s.tgt[j] as usize) as usize;
                        }
                        if j >= seq / 2 {
                            let r = &logits[(i * seq + j) * CLASSES..(i * seq + j + 1) * CLASSES];
                            hit += (argmax(r) == s.class) as usize;
                            cn += 1;
                        }
                    }
                }
            }
            cols.push((format!("{regime}_bits"), nll_sum / nll_n as f64 / std::f64::consts::LN_2));
            cols.push((format!("{regime}_acc"), hit as f64 / cn as f64));
            cols.push((format!("{regime}_vacc"), vhit as f64 / nll_n as f64));
        }
    }
    cols
}

fn train(cfg: &Cfg) {
    let tag = std::env::var("SIG_TAG").unwrap_or_default();
    let steps: usize = env_or("SIG_ITERS", 4000);
    let batch: usize = env_or("SIG_BATCH", 16);
    let ctx: usize = 64;
    let lr: f64 = env_or("SIG_LR", 0.003);
    let log: usize = env_or("SIG_LOG", 500);
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    let rt = cuda();
    let step = lm_train(&cfg.dims(batch, ctx), beta1, beta2, 1e-8);
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &train_barriers(&step), &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let ins = ins_of(cfg, lm, &prog, true);
    let hyper = input(&prog, step.hyper);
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
    for s in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let lr_t = lr * (0.05 + 0.95 * cos);
        let seqs: Vec<Seq> = (0..batch).map(|_| make_seq("train", &mut rng, ctx)).collect();
        write_batch(&rt, &prog, &ins, &batch_of(cfg, &seqs, batch));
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
        // reading forces a sync on the shared GPU: sample the loss every 25 steps
        if (s + 1) % 25 == 0 {
            running += 25.0 * prog.read(&rt, couts[0])[0] as f64 / batch as f64;
        }
        for &(old, new) in &swaps {
            prog.swap(old, new);
        }
        if (s + 1) % log == 0 {
            println!(
                "step {} train_loss(nats, both heads) {:.3} elapsed {:.0}s",
                s + 1,
                running / log as f64,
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
    let mut cols = evaluate(&rt, cfg, &params, env_or("SIG_EVAL", 500));
    cols.push(("steps_per_second".into(), rate));
    let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.4}")).collect();
    let row = format!(
        "{{\"model\": \"{}\", \"steps_in\": {}, \"feat\": {}, \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"lr\": {lr}, \"iters\": {steps}, \"params\": {n_params}, \"seed\": {}, {}}}",
        cfg.model,
        cfg.steps as u8,
        cfg.feat as u8,
        cfg.dim,
        cfg.layers,
        cfg.seed,
        cols_s.join(", ")
    );
    println!("{row}");
    std::fs::write(
        format!("/tmp/opencode/threads/sig/sig_{tag}_{}.json", cfg.seed),
        row + "\n",
    )
    .unwrap();
}

fn main() {
    let cfg = Cfg::from_env();
    if std::env::args().any(|a| a == "verify") {
        verify(&cfg);
    } else {
        train(&cfg);
    }
}
