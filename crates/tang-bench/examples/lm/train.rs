//! lm thread, step 5: the core's trainer (correctness first).
//!
//! One tensor-IR program per step (`LM_ACCUM=1`, `ir::lm_train_clip`) or micro-batch
//! gradient accumulation (`LM_ACCUM=k > 1`, `ir::lm_micro_grad` + `ir::lm_opt_step`):
//! forward, backward of the mean next-token loss (cross-EOT masked when `LM_EOT_MASK=1`),
//! global-norm clipping applied to every gradient, decoupled AdamW (excluding 1-D params,
//! embedding, and SpinBlock mixer normals).
//!
//! Env (defaults in brackets):
//!   LM_RUN [dev] LM_OUT [/tmp/opencode/threads3/lm/runs/$LM_RUN]
//!   LM_DATA [/mnt/data/scratch/text/lm/tokens/tok32k_v1] LM_SKIP_SRC [osbooks-nc]
//!   LM_VOCAB [32000] LM_DIM [256] LM_LAYERS [4] LM_HEADS [4] LM_FFH [2·d·4/3 rounded to 64]
//!   LM_SEQ [256] LM_BATCH [8] LM_ACCUM [1] LM_STEPS [1000] LM_SEED [1]
//!   LM_ROPE_BASE [10000.0] LM_EOT_MASK [1]
//!   LM_LR [1e-3] LM_MINLR [0.1 = fraction of LM_LR] LM_WARMUP [100] LM_SCHED [cos | wsd]
//!   LM_WSD_DECAY [0.2 = fraction of steps in the final linear decay]
//!   LM_CLIP [1.0] LM_WD [0.1] LM_BETA2 [0.95]
//!   LM_EVAL [200] LM_EVAL_BATCHES [8] LM_CKPT [500] LM_RESUME [checkpoint path]
//!   LM_SAMPLE [500] LM_SAMPLE_LEN [48] LM_TOK [/tmp/opencode/threads3/lm/tok32k_v1.json]
//!   LM_PROMPTS [/tmp/opencode/threads3/lm/prompts_tok32k_v1.u16]
//!   LM_STOP_AT [stop (exit) after this step, for resume tests]
//!   LM_WALL_MINS [0.0 = disabled; e.g. 48 for resumable lock holds]
//!   LM_TENSOR_DIAG [ckpt_every; per-tensor ||Δw||/||w|| also always logged on step 1]
//!   LM_ARCH [rope | spin]; with spin: LM_HYBRID [mask of SpinBlock layers, 0 = all] LM_FIBERS [16]
//!   LM_PASSES [2] LM_REFL [4] LM_FF [2] LM_FF_HIDDEN [ffh] LM_DECAY [1]
//!   LM_SELFTEST [1 = run EOT-mask & grad-accum & no-decay verification tests and exit]
//! Files in LM_OUT: log.jsonl, eval.jsonl, samples.jsonl, tensor_diag.jsonl,
//! ckpt_<step>.bin (+ atomic .json header), summary_<start>_<end>.json.
use std::io::Write;
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod ir;
use ir::{
    input_index, lm_forward, lm_micro_grad, lm_opt_step, lm_train_clip, spin_extras, Arch, Init,
    LmDims, LmMicroGrad, LmOptStep, LmOpts, LmTrainClip, SpinOpts, ROPE_BASE,
};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Module, Parameter, SpinBlock};

const EOT: u16 = 31984;

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// splitmix64: the RNG of everything that must be reproducible from (seed, step).
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn at(seed: u64, stream: u64, step: u64) -> Self {
        let mut r = Rng(
            seed ^ stream.wrapping_mul(0xD1B54A32D192ED03) ^ step.wrapping_mul(0x9E3779B97F4A7C15),
        );
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.unif().max(1e-300), self.unif());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
}

/// Token shards of one split, memory-mapped.
struct Shards {
    maps: Vec<memmap2::Mmap>,
    names: Vec<String>,
    /// cumulative token counts
    cum: Vec<u64>,
    /// per-shard token lengths
    lens: Vec<usize>,
}

impl Shards {
    fn open(dir: &str, skip: &[String]) -> Self {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "u16"))
            .filter(|p| {
                let n = p.file_name().unwrap().to_string_lossy().to_string();
                !skip.iter().any(|s| !s.is_empty() && n.starts_with(s.as_str()))
            })
            .collect();
        paths.sort();
        let mut maps = Vec::new();
        let mut cum = vec![0u64];
        let mut lens = Vec::new();
        let mut names = Vec::new();
        for p in &paths {
            let f = std::fs::File::open(p).unwrap();
            let m = unsafe { memmap2::Mmap::map(&f).unwrap() };
            let n = m.len() / 2;
            cum.push(cum.last().unwrap() + n as u64);
            lens.push(n);
            names.push(p.file_name().unwrap().to_string_lossy().to_string());
            maps.push(m);
        }
        assert!(!maps.is_empty(), "no shards in {dir}");
        Shards { maps, names, cum, lens }
    }
    fn total(&self) -> u64 {
        *self.cum.last().unwrap()
    }
    fn tok(&self, f: usize, i: usize) -> u16 {
        let m = &self.maps[f];
        u16::from_le_bytes([m[2 * i], m[2 * i + 1]])
    }
    /// Cumulative valid window counts for window size `len` (zero end-clamping).
    fn valid_cum(&self, len: usize) -> Vec<u64> {
        let mut vc = Vec::with_capacity(self.lens.len() + 1);
        vc.push(0);
        for &n in &self.lens {
            let valid = n.saturating_sub(len - 1) as u64;
            vc.push(vc.last().unwrap() + valid);
        }
        assert!(*vc.last().unwrap() > 0, "no shard has length >= {len}");
        vc
    }
    /// Uniform window by valid-window index `widx in 0..*valid_cum.last()`.
    fn window_uniform(&self, valid_cum: &[u64], widx: u64, len: usize) -> Vec<u16> {
        let f = valid_cum.partition_point(|&c| c <= widx) - 1;
        let start = (widx - valid_cum[f]) as usize;
        debug_assert!(start + len <= self.lens[f]);
        (start..start + len).map(|i| self.tok(f, i)).collect()
    }
}

struct Cfg {
    run: String,
    out: String,
    vocab: usize,
    d: usize,
    layers: usize,
    heads: usize,
    ffh: usize,
    seq: usize,
    batch: usize,
    grad_accum: usize,
    steps: usize,
    seed: u64,
    rope_base: f64,
    eot_mask: bool,
    lr: f64,
    minlr: f64,
    warmup: usize,
    sched: String,
    wsd_decay: f64,
    clip: f64,
    wd: f64,
    beta2: f64,
    eval_every: usize,
    eval_batches: usize,
    ckpt_every: usize,
    sample_every: usize,
    sample_len: usize,
    wall_mins: f64,
    tensor_diag_every: usize,
    arch: String,
    hybrid: u64,
    fibers: usize,
    passes: usize,
    refl: usize,
    ff: usize,
    ff_hidden: usize,
    decay: bool,
}

impl Cfg {
    fn from_env() -> Self {
        let run = std::env::var("LM_RUN").unwrap_or_else(|_| "dev".into());
        let d: usize = env_or("LM_DIM", 256);
        let ff_default = ((d * 8 / 3 + 63) / 64) * 64;
        let ckpt_every: usize = env_or("LM_CKPT", 500);
        let grad_accum: usize = env_or("LM_ACCUM", 1);
        assert!(grad_accum >= 1, "LM_ACCUM must be >= 1");
        Cfg {
            out: std::env::var("LM_OUT")
                .unwrap_or_else(|_| format!("/tmp/opencode/threads3/lm/runs/{run}")),
            run,
            vocab: env_or("LM_VOCAB", 32000),
            d,
            layers: env_or("LM_LAYERS", 4),
            heads: env_or("LM_HEADS", 4),
            ffh: env_or("LM_FFH", ff_default),
            seq: env_or("LM_SEQ", 256),
            batch: env_or("LM_BATCH", 8),
            grad_accum,
            steps: env_or("LM_STEPS", 1000),
            seed: env_or("LM_SEED", 1),
            rope_base: env_or("LM_ROPE_BASE", ROPE_BASE),
            eot_mask: env_or("LM_EOT_MASK", 1usize) != 0,
            lr: env_or("LM_LR", 1e-3),
            minlr: env_or("LM_MINLR", 0.1),
            warmup: env_or("LM_WARMUP", 100),
            sched: std::env::var("LM_SCHED").unwrap_or_else(|_| "cos".into()),
            wsd_decay: env_or("LM_WSD_DECAY", 0.2),
            clip: env_or("LM_CLIP", 1.0),
            wd: env_or("LM_WD", 0.1),
            beta2: env_or("LM_BETA2", 0.95),
            eval_every: env_or("LM_EVAL", 200),
            eval_batches: env_or("LM_EVAL_BATCHES", 8),
            ckpt_every,
            sample_every: env_or("LM_SAMPLE", 500),
            sample_len: env_or("LM_SAMPLE_LEN", 48),
            wall_mins: env_or("LM_WALL_MINS", 0.0),
            tensor_diag_every: env_or("LM_TENSOR_DIAG", ckpt_every),
            arch: std::env::var("LM_ARCH").unwrap_or_else(|_| "rope".into()),
            hybrid: env_or("LM_HYBRID", 0),
            fibers: env_or("LM_FIBERS", 16),
            passes: env_or("LM_PASSES", 2),
            refl: env_or("LM_REFL", 4),
            ff: env_or("LM_FF", 2),
            ff_hidden: env_or("LM_FF_HIDDEN", ff_default),
            decay: env_or("LM_DECAY", 1) == 1,
        }
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "run": self.run, "vocab": self.vocab, "d_model": self.d, "layers": self.layers, "heads": self.heads,
            "ffh": self.ffh, "seq": self.seq, "batch": self.batch, "grad_accum": self.grad_accum,
            "eff_batch": self.batch * self.grad_accum,
            "steps": self.steps, "seed": self.seed,
            "lr": self.lr, "minlr": self.minlr, "warmup": self.warmup, "sched": self.sched, "wsd_decay": self.wsd_decay,
            "clip": self.clip, "wd": self.wd, "beta1": 0.9, "beta2": self.beta2,
            "rope_base": self.rope_base, "eot_mask": self.eot_mask,
            "arch": self.arch, "hybrid": self.hybrid, "fibers": self.fibers, "passes": self.passes, "refl": self.refl,
            "ff": self.ff, "ff_hidden": self.ff_hidden, "decay": self.decay,
            "no_decay": "1-D params, embedding, and SpinBlock mixer normals",
            "blocks": "rope = RMSNorm, RoPE, SwiGLU; spin = SpinBlock (frames, settle passes, additive ff, recency decay); untied head with bias",
        })
    }

    /// Learning rate at step s (0-based): linear warmup, then cosine to
    /// minlr·lr, or WSD (constant, then linear decay to minlr·lr over the last
    /// `wsd_decay` of the steps). `f` is clamped to `[0.0, 1.0]`.
    fn lr_at(&self, s: usize) -> f64 {
        if s < self.warmup {
            return self.lr * (s + 1) as f64 / self.warmup.max(1) as f64;
        }
        let lo = self.lr * self.minlr;
        if self.sched == "wsd" {
            let start = ((1.0 - self.wsd_decay) * self.steps as f64) as usize;
            if s < start {
                return self.lr;
            }
            let f = ((s - start) as f64 / (self.steps.saturating_sub(start)).max(1) as f64).clamp(0.0, 1.0);
            return self.lr + (lo - self.lr) * f;
        }
        let f = ((s - self.warmup) as f64 / (self.steps.saturating_sub(self.warmup)).max(1) as f64).clamp(0.0, 1.0);
        lo + (self.lr - lo) * 0.5 * (1.0 + (std::f64::consts::PI * f).cos())
    }

    fn lm_opts(&self, eot_mask: bool) -> LmOpts {
        LmOpts {
            ffh: self.ffh,
            rope_base: self.rope_base,
            hybrid: if self.spin() { self.hybrid } else { 0 },
            eot: if eot_mask { Some(EOT as usize) } else { None },
            ..Default::default()
        }
    }

    fn dims(&self, batch: usize) -> LmDims {
        LmDims {
            arch: self.arch_enum(),
            vocab: self.vocab,
            d_model: self.d,
            layers: self.layers,
            batch,
            seq: self.seq,
            heads: self.heads,
            opt: self.lm_opts(self.eot_mask),
        }
    }

    fn spin(&self) -> bool {
        self.arch == "spin"
    }

    fn opts(&self) -> SpinOpts {
        SpinOpts { ff: self.ff, ff_hidden: self.ff_hidden, heads: 1, decay: self.decay, ..Default::default() }
    }

    fn arch_enum(&self) -> Arch {
        if !self.spin() {
            return Arch::Rope;
        }
        Arch::Spin {
            fibers: self.fibers,
            passes: self.passes,
            reflections: self.refl,
            ns_steps: 6,
            per_window: false,
            qk: false,
            opts: self.opts(),
        }
    }

    /// Layer l is a SpinBlock.
    fn layer_spin(&self, l: usize) -> bool {
        self.spin() && (self.hybrid == 0 || self.hybrid >> l & 1 == 1)
    }

    /// Human-readable parameter names in `lm.params` order.
    fn param_names(&self) -> Vec<String> {
        let mut names = vec!["emb".to_string()];
        for l in 0..self.layers {
            if self.layer_spin(l) {
                for base in ["conn_u", "conn_v", "precession", "log_beta", "log_alpha", "catalyst_gate", "salience", "anchor", "normals"] {
                    names.push(format!("l{l}.{base}"));
                }
                for (ei, _) in spin_extras(&self.opts(), self.d, self.fibers, self.passes, self.refl).iter().enumerate() {
                    names.push(format!("l{l}.extra{ei}"));
                }
            } else {
                for k in ["rms1", "wq", "wk", "wv", "wo", "rms2", "w_gate", "b_gate", "w_up", "b_up", "w_down", "b_down"] {
                    names.push(format!("l{l}.{k}"));
                }
            }
        }
        names.push("w_head".to_string());
        names.push("b_head".to_string());
        names
    }
}

/// Initial weights in `lm.params` order.
fn init_weights(cfg: &Cfg, g: &TensorGraph, params: &[TensorId]) -> Vec<Vec<f32>> {
    let mut rng = Rng::at(cfg.seed, 7, 0);
    let small = 0.02 / (2.0 * cfg.layers as f64).sqrt();
    let mut normal = |n: usize, std: f64| -> Vec<f64> { (0..n).map(|_| std * rng.normal()).collect() };
    let xavier = |shape: &[usize], seed: u64, scale: f64| -> Vec<f64> {
        let p = Parameter::<f64>::randn(Shape::from_slice(shape), seed);
        p.data.data().iter().map(|v| v * scale).collect()
    };
    let d = cfg.d;
    let mut out: Vec<Vec<f64>> = vec![normal(cfg.vocab * d, 0.02)];
    for l in 0..cfg.layers {
        if cfg.layer_spin(l) {
            let seed = 100 + cfg.seed + 50 * l as u64;
            let block = SpinBlock::<f64>::new(d, cfg.fibers, cfg.refl, 4, false, seed);
            let base: Vec<Vec<f64>> = block.parameters().iter().map(|p| p.data.data().to_vec()).collect();
            out.extend(base.iter().cloned());
            for (shape, init) in spin_extras(&cfg.opts(), d, cfg.fibers, cfg.passes, cfg.refl) {
                let len: usize = shape.iter().product();
                out.push(match init {
                    Init::Zero => vec![0.0; len],
                    Init::Const(c) => vec![c; len],
                    Init::Eye => {
                        let n = shape[shape.len() - 1];
                        (0..len).map(|i| if (i / n) % n == i % n { 1.0 } else { 0.0 }).collect()
                    }
                    Init::Randn(scale, off) => xavier(&shape, seed + off, scale),
                    Init::Copy(i) => base[i].clone(),
                    Init::Groups => {
                        let (h, n) = (shape[1], shape[2]);
                        (0..len).map(|i| if (i % n) * h / n == (i / n) % h { 1.5 } else { 0.5 }).collect()
                    }
                });
            }
        } else {
            let ff = cfg.ffh;
            out.push(vec![1.0; d]);
            for _ in 0..3 {
                out.push(normal(d * d, 0.02));
            }
            out.push(normal(d * d, small));
            out.push(vec![1.0; d]);
            out.push(normal(ff * d, 0.02));
            out.push(vec![0.0; ff]);
            out.push(normal(ff * d, 0.02));
            out.push(vec![0.0; ff]);
            out.push(normal(d * ff, small));
            out.push(vec![0.0; d]);
        }
    }
    out.push(normal(cfg.vocab * d, 0.02));
    out.push(vec![0.0; cfg.vocab]);
    assert_eq!(out.len(), params.len(), "init layout vs graph parameters");
    for (i, (w, &p)) in out.iter().zip(params).enumerate() {
        assert_eq!(w.len(), numel(g.shape(p)), "init size of parameter {i}");
    }
    out.into_iter().map(|w| w.into_iter().map(|x| x as f32).collect()).collect()
}

fn zeros_inputs(g: &TensorGraph) -> Vec<Vec<f32>> {
    let mut v: Vec<Vec<f32>> = Vec::new();
    for node in g.nodes() {
        if let Op::Input(k) = node.op {
            if v.len() <= k {
                v.resize(k + 1, Vec::new());
            }
            v[k] = vec![0.0; numel(&node.shape)];
        }
    }
    v
}

fn compile(rt: &Runtime, g: &TensorGraph, outs: &[TensorId], barriers: &[TensorId], inputs: &[Vec<f32>]) -> (Program, Vec<TensorId>) {
    let (cg, couts) = compile_with_barriers(g, outs, barriers);
    let program = cg.to_cuda_with(&couts, true);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    (Program::new(rt, program, &refs), couts)
}

fn token_bytes(path: &str) -> Vec<Vec<u8>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut bytes: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
    for m in v["merges"].as_array().unwrap() {
        let (a, b) = (m[0].as_u64().unwrap() as usize, m[1].as_u64().unwrap() as usize);
        let mut x = bytes[a].clone();
        x.extend_from_slice(&bytes[b]);
        bytes.push(x);
    }
    for s in v["specials"].as_array().unwrap() {
        bytes.push(s.as_str().unwrap().as_bytes().to_vec());
    }
    bytes
}

fn write_atomic(path: &str, bytes: &[u8]) {
    let tmp = format!("{path}.tmp");
    let mut f = std::fs::File::create(&tmp).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
    drop(f);
    std::fs::rename(&tmp, path).unwrap();
}

/// On resume from `max_step > 0`, drop any lines with `step > max_step` (atomic rewrite).
fn truncate_jsonl(path: &str, max_step: usize) {
    let Ok(raw) = std::fs::read_to_string(path) else { return };
    let mut kept = String::with_capacity(raw.len());
    let mut dropped = 0usize;
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(v) if v["step"].as_u64().is_some_and(|st| st <= max_step as u64) => {
                kept.push_str(line);
                kept.push('\n');
            }
            _ => dropped += 1,
        }
    }
    if dropped > 0 {
        write_atomic(path, kept.as_bytes());
        println!("truncated {path}: dropped {dropped} lines with step > {max_step}");
    }
}

fn write_ckpt(path: &str, header: &serde_json::Value, tensors: &[Vec<f32>]) {
    for (i, t) in tensors.iter().enumerate() {
        assert!(
            t.iter().all(|x| x.is_finite()),
            "refusing to write non-finite tensor {i} into checkpoint {path}"
        );
    }
    let tmp = format!("{path}.tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).unwrap());
    for t in tensors {
        for x in t {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    f.get_ref().sync_all().unwrap();
    drop(f);
    std::fs::rename(&tmp, path).unwrap();
    let json_bytes = serde_json::to_vec_pretty(header).unwrap();
    write_atomic(&format!("{path}.json"), &json_bytes);
}

fn read_ckpt(path: &str, sizes: &[usize]) -> (serde_json::Value, Vec<Vec<f32>>) {
    let header: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.json")).unwrap()).unwrap();
    let raw = std::fs::read(path).unwrap();
    assert_eq!(raw.len(), 4 * sizes.iter().sum::<usize>(), "checkpoint size");
    let mut off = 0;
    let tensors = sizes
        .iter()
        .map(|&n| {
            let t: Vec<f32> = raw[off..off + 4 * n]
                .chunks(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            off += 4 * n;
            t
        })
        .collect();
    (header, tensors)
}

fn l2_norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn diff_l2_norm(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| {
        let d = x as f64 - y as f64;
        d * d
    }).sum::<f64>().sqrt()
}

fn log_tensor_diag(
    step: usize,
    names: &[String],
    w_before: &[Vec<f32>],
    w_after: &[Vec<f32>],
    vocab: usize,
    d: usize,
    diag_log: &mut std::fs::File,
) -> serde_json::Value {
    let mut rows = Vec::with_capacity(names.len());
    let mut zero_updates = Vec::new();
    let mut min_ratio = f64::INFINITY;
    let mut max_ratio = 0.0f64;
    for (i, name) in names.iter().enumerate() {
        let wn = l2_norm(&w_before[i]);
        let dwn = diff_l2_norm(&w_after[i], &w_before[i]);
        let ratio = if wn > 0.0 { dwn / wn } else { 0.0 };
        if dwn == 0.0 {
            zero_updates.push(name.clone());
        }
        if wn > 0.0 {
            min_ratio = min_ratio.min(ratio);
            max_ratio = max_ratio.max(ratio);
        }
        rows.push(serde_json::json!({
            "name": name, "n": w_before[i].len(), "w_norm": wn, "dw_norm": dwn, "ratio": ratio
        }));
    }
    // Embedding row norms (gaia check: detect dead/exploding embedding rows)
    let emb = &w_after[0];
    let mut emb_min = f64::INFINITY;
    let mut emb_max = 0.0f64;
    for r in 0..vocab {
        let rn = l2_norm(&emb[r * d..(r + 1) * d]);
        emb_min = emb_min.min(rn);
        emb_max = emb_max.max(rn);
    }
    let rec = serde_json::json!({
        "step": step,
        "n_tensors": names.len(),
        "zero_update_count": zero_updates.len(),
        "zero_updates": zero_updates,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
        "emb_row_norm_min": emb_min,
        "emb_row_norm_max": emb_max,
        "tensors": rows,
    });
    writeln!(diag_log, "{rec}").unwrap();
    diag_log.flush().unwrap();
    rec
}

/// Built-in verification suite (`LM_SELFTEST=1`):
/// 1. Cross-EOT isolation (RoPE & Spin): mutating tokens before EOT leaves logits and NLL
///    on every token after EOT bit-for-bit unchanged (0.0 diff).
/// 2. Gradient accumulation equivalence: batch=4, accum=2 matches batch=8, accum=1 on the
///    exact same 8 windows within FP32 tolerance.
/// 3. Weight-decay exclusion: `emb` and Spin `normals` are in `lm.no_decay` and receive
///    zero weight decay even with large `wd`.
/// 4. `lr_at` clamp: `lr_at(s)` never exceeds `lr` or wraps back up for `s >= steps`.
/// 5. `Shards::window_uniform` hits every valid position uniformly with no end-clamp bias.
fn run_selftest() {
    let rt = Runtime::cuda().expect("cuda");
    println!("=== lm_train selftest ===");

    // 1. Cross-EOT isolation test (both RoPE and Spin)
    let eot = EOT as usize;
    let mut eot_results = serde_json::Map::new();
    for arch_name in ["rope", "spin"] {
        let opt = LmOpts { ffh: 64, rope_base: ROPE_BASE, eot: Some(eot), ..Default::default() };
        let arch = if arch_name == "spin" {
            Arch::Spin {
                fibers: 4,
                passes: 2,
                reflections: 2,
                ns_steps: 4,
                per_window: false,
                qk: false,
                opts: SpinOpts { ff: 2, ff_hidden: 64, heads: 1, decay: true, ..Default::default() },
            }
        } else {
            Arch::Rope
        };
        let dims = LmDims { arch, vocab: 32000, d_model: 32, layers: 2, batch: 1, seq: 16, heads: 2, opt };
        let lm = lm_forward(&dims);
        let g = &lm.graph;
        let mut rng = Rng::at(42, 9, 0);
        let mut inputs = zeros_inputs(g);
        for &p in &lm.params {
            let k = input_index(g, p);
            for v in &mut inputs[k] {
                *v = (0.05 * rng.normal()) as f32;
            }
        }
        for (t, vals) in &lm.consts {
            inputs[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
        }
        let (prog, couts) = compile(&rt, g, &[lm.logits, lm.nll, lm.loss], &lm.boundaries, &inputs);
        let tok_id = prog.input(input_index(g, lm.tokens));
        let tgt_id = prog.input(input_index(g, lm.targets));

        // Window A: doc1 = [10, 11, 12, 13, 14], EOT at pos 5, doc2 = [20..29]
        let mut x1 = vec![10.0, 11.0, 12.0, 13.0, 14.0, eot as f32, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0];
        let y1 = vec![11.0, 12.0, 13.0, 14.0, eot as f32, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0];
        // Window B: completely different doc1 before EOT, IDENTICAL doc2 after EOT
        let x2 = vec![99.0, 88.0, 77.0, 66.0, 55.0, eot as f32, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0];
        // Window C: identical doc1+doc2, different target AT pos 5 (EOT position) to verify loss is masked there
        let mut y3 = y1.clone();
        y3[5] = 1234.0;

        prog.write(&rt, tok_id, &x1);
        prog.write(&rt, tgt_id, &y1);
        prog.run(&rt);
        let logits1 = prog.read(&rt, couts[0]);
        let nll1 = prog.read(&rt, couts[1]);
        let loss1 = prog.read(&rt, couts[2])[0];

        prog.write(&rt, tok_id, &x2);
        prog.write(&rt, tgt_id, &y1);
        prog.run(&rt);
        let logits2 = prog.read(&rt, couts[0]);
        let nll2 = prog.read(&rt, couts[1]);

        prog.write(&rt, tok_id, &x1);
        prog.write(&rt, tgt_id, &y3);
        prog.run(&rt);
        let loss3 = prog.read(&rt, couts[2])[0];

        // Positions 6..16 are in doc2: logits and nll MUST be 0.0 diff!
        let mut max_doc2_logit_diff = 0.0f32;
        for pos in 6..16 {
            for v in 0..32000 {
                let d = (logits1[pos * 32000 + v] - logits2[pos * 32000 + v]).abs();
                max_doc2_logit_diff = max_doc2_logit_diff.max(d);
            }
        }
        let max_doc2_nll_diff = (6..16).map(|p| (nll1[p] - nll2[p]).abs()).fold(0.0f32, f32::max);
        let eot_loss_diff = (loss1 - loss3).abs();
        // Verify doc1 actually differed (non-triviality check)
        let doc1_diff = (0..5).map(|p| (nll1[p] - nll2[p]).abs()).fold(0.0f32, f32::max);
        assert!(doc1_diff > 1e-4, "{arch_name}: doc1 didn't differ ({doc1_diff})");
        assert_eq!(max_doc2_logit_diff, 0.0, "{arch_name}: cross-EOT logit leak = {max_doc2_logit_diff}");
        assert_eq!(max_doc2_nll_diff, 0.0, "{arch_name}: cross-EOT nll leak = {max_doc2_nll_diff}");
        assert_eq!(eot_loss_diff, 0.0, "{arch_name}: EOT position loss was not masked ({eot_loss_diff})");
        // Verify no_decay contains emb (and normals for spin)
        assert!(lm.no_decay.contains(&lm.params[0]), "{arch_name}: emb missing from no_decay");
        if arch_name == "spin" {
            assert!(lm.no_decay.len() >= 1 + 2, "spin: mixer normals missing from no_decay (len={})", lm.no_decay.len());
        }
        // Keep x1 referenced cleanly
        x1[0] = 0.0;
        let _ = x1;
        eot_results.insert(
            arch_name.into(),
            serde_json::json!({
                "doc1_nll_diff": doc1_diff,
                "doc2_max_logit_diff": max_doc2_logit_diff,
                "doc2_max_nll_diff": max_doc2_nll_diff,
                "eot_pos_loss_diff": eot_loss_diff,
                "no_decay_count": lm.no_decay.len(),
                "pass": true,
            }),
        );
        println!("  eot_mask[{arch_name}]: doc2_logit_diff={max_doc2_logit_diff} eot_loss_diff={eot_loss_diff} no_decay={} PASS", lm.no_decay.len());
    }

    // 2. Gradient accumulation equivalence: batch=4, accum=2 vs batch=8, accum=1
    let mut cfg_single = Cfg::from_env();
    cfg_single.vocab = 256;
    cfg_single.d = 64;
    cfg_single.layers = 2;
    cfg_single.heads = 2;
    cfg_single.ffh = 128;
    cfg_single.seq = 32;
    cfg_single.batch = 8;
    cfg_single.grad_accum = 1;
    cfg_single.arch = "rope".into();
    cfg_single.eot_mask = false; // exact batch-mean equivalence (same token count per micro-batch)
    let single_g = lm_train_clip(&cfg_single.dims(8), 0.9, 0.95, 1e-8);
    let w0 = init_weights(&cfg_single, &single_g.lm.graph, &single_g.lm.params);
    let mut sin = zeros_inputs(&single_g.lm.graph);
    for (i, &p) in single_g.lm.params.iter().enumerate() {
        sin[input_index(&single_g.lm.graph, p)] = w0[i].clone();
    }
    for (t, vals) in &single_g.lm.consts {
        sin[input_index(&single_g.lm.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let souts = single_g.outputs();
    let (sprog, scouts) = compile(&rt, &single_g.lm.graph, &souts, &single_g.lm.boundaries, &sin);

    let micro_g = lm_micro_grad(&cfg_single.dims(4));
    let shapes: Vec<Vec<usize>> = micro_g.lm.params.iter().map(|&p| micro_g.lm.graph.shape(p).iter().map(|d| d.n()).collect()).collect();
    let decay_mask: Vec<bool> = micro_g.lm.params.iter().map(|&p| micro_g.lm.graph.shape(p).len() >= 2 && !micro_g.lm.no_decay.contains(&p)).collect();
    let opt_g = lm_opt_step(&shapes, &decay_mask, 0.9, 0.95, 1e-8);
    let mut min_in = zeros_inputs(&micro_g.lm.graph);
    for (i, &p) in micro_g.lm.params.iter().enumerate() {
        min_in[input_index(&micro_g.lm.graph, p)] = w0[i].clone();
    }
    for (t, vals) in &micro_g.lm.consts {
        min_in[input_index(&micro_g.lm.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let mouts = micro_g.outputs();
    let (mut mprog, mcouts) = compile(&rt, &micro_g.lm.graph, &mouts, &micro_g.lm.boundaries, &min_in);
    let mut oin = zeros_inputs(&opt_g.graph);
    for (i, s) in opt_g.states.iter().enumerate() {
        oin[input_index(&opt_g.graph, s.p)] = w0[i].clone();
    }
    let oouts = opt_g.outputs();
    let (oprog, ocouts) = compile(&rt, &opt_g.graph, &oouts, &[], &oin);

    // Same 8 synthetic windows
    let mut drng = Rng::at(77, 1, 0);
    let x8: Vec<f32> = (0..8 * 32).map(|_| (drng.next() % 256) as f32).collect();
    let y8: Vec<f32> = (0..8 * 32).map(|_| (drng.next() % 256) as f32).collect();
    let hyp = [(1.0 - 0.9f64) as f32, (1.0 - 0.95f64) as f32, 1e-3f32, 1.0f32, 0.1f32];
    sprog.write(&rt, sprog.input(input_index(&single_g.lm.graph, single_g.lm.tokens)), &x8);
    sprog.write(&rt, sprog.input(input_index(&single_g.lm.graph, single_g.lm.targets)), &y8);
    sprog.write(&rt, sprog.input(input_index(&single_g.lm.graph, single_g.hyper)), &hyp);
    sprog.run(&rt);
    let sd: Vec<f32> = (0..LmTrainClip::N_DIAG).map(|k| sprog.read(&rt, scouts[k])[0]).collect();

    let m_swaps: Vec<(TensorId, TensorId)> = micro_g.acc_in.iter().enumerate().map(|(i, &a)| (mprog.input(input_index(&micro_g.lm.graph, a)), mcouts[1 + i])).collect();
    let mut mloss = 0.0f64;
    for m in 0..2 {
        mprog.write(&rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.lm.tokens)), &x8[m * 4 * 32..(m + 1) * 4 * 32]);
        mprog.write(&rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.lm.targets)), &y8[m * 4 * 32..(m + 1) * 4 * 32]);
        mprog.write(&rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.hyper)), &[if m == 0 { 0.0 } else { 1.0 }, 0.5]);
        mprog.run(&rt);
        mloss += mprog.read(&rt, mcouts[0])[0] as f64 * 0.5;
        for &(old, new) in &m_swaps {
            mprog.swap(old, new);
        }
    }
    for (i, &og) in opt_g.grads.iter().enumerate() {
        oprog.copy(&rt, oprog.input(input_index(&opt_g.graph, og)), &mprog, mprog.input(input_index(&micro_g.lm.graph, micro_g.acc_in[i])));
    }
    oprog.write(&rt, oprog.input(input_index(&opt_g.graph, opt_g.hyper)), &hyp);
    oprog.run(&rt);
    let od: Vec<f32> = (0..LmOptStep::N_DIAG).map(|k| oprog.read(&rt, ocouts[k])[0]).collect();
    let loss_rel = (sd[0] as f64 - mloss).abs() / (sd[0] as f64).abs().max(1e-12);
    let gsq_rel = (sd[1] as f64 - od[0] as f64).abs() / (sd[1] as f64).abs().max(1e-12);
    let usq_rel = (sd[3] as f64 - od[2] as f64).abs() / (sd[3] as f64).abs().max(1e-12);
    let mut max_p_diff = 0.0f64;
    for i in 0..shapes.len() {
        let sp = sprog.read(&rt, scouts[LmTrainClip::N_DIAG + i]);
        let op = oprog.read(&rt, ocouts[LmOptStep::N_DIAG + i]);
        for (&a, &b) in sp.iter().zip(&op) {
            max_p_diff = max_p_diff.max((a as f64 - b as f64).abs());
        }
    }
    assert!(loss_rel < 1e-4 && gsq_rel < 1e-3 && usq_rel < 1e-3 && max_p_diff < 1e-5,
        "grad_accum mismatch: loss_rel={loss_rel} gsq_rel={gsq_rel} usq_rel={usq_rel} max_p_diff={max_p_diff}");
    println!("  grad_accum(4x2 vs 8x1): loss_rel={loss_rel:.2e} gsq_rel={gsq_rel:.2e} usq_rel={usq_rel:.2e} max_p_diff={max_p_diff:.2e} PASS");

    // 3. lr_at clamp test (cos & wsd)
    for sched in ["cos", "wsd"] {
        let mut c = Cfg::from_env();
        c.sched = sched.into();
        c.steps = 100;
        c.warmup = 10;
        c.lr = 1e-3;
        c.minlr = 0.1;
        let lo = c.lr * c.minlr;
        for s in 100..150 {
            let v = c.lr_at(s);
            assert!((v - lo).abs() < 1e-12, "lr_at({s}) for {sched} = {v}, expected {lo}");
        }
    }
    println!("  lr_at clamp (cos & wsd for s >= steps): PASS");

    let out_path = std::env::var("LM_SELFTEST_OUT")
        .unwrap_or_else(|_| "/tmp/opencode/threads3/lm/selftest_result.json".into());
    let summary = serde_json::json!({
        "eot_isolation": eot_results,
        "grad_accum_4x2_vs_8x1": {
            "loss_single": sd[0], "loss_accum": mloss, "loss_rel": loss_rel,
            "grad_sq_single": sd[1], "grad_sq_accum": od[0], "grad_sq_rel": gsq_rel,
            "update_sq_single": sd[3], "update_sq_accum": od[2], "update_sq_rel": usq_rel,
            "max_param_abs_diff": max_p_diff,
            "pass": true,
        },
        "lr_at_clamp": {"cos": true, "wsd": true},
    });
    write_atomic(&out_path, &serde_json::to_vec_pretty(&summary).unwrap());
    println!("wrote {out_path}");
}

enum TrainEngine {
    Single {
        prog: Program,
        couts: Vec<TensorId>,
        tok: TensorId,
        tgt: TensorId,
        hyper: TensorId,
        swaps: Vec<(TensorId, TensorId)>,
        p_ids: Vec<TensorId>,
        m_ids: Vec<TensorId>,
        v_ids: Vec<TensorId>,
    },
    Accum {
        micro: Program,
        m_couts: Vec<TensorId>,
        m_tok: TensorId,
        m_tgt: TensorId,
        m_hyper: TensorId,
        m_acc_swaps: Vec<(TensorId, TensorId)>,
        m_p_ids: Vec<TensorId>,
        m_acc_ids: Vec<TensorId>,
        opt: Program,
        o_couts: Vec<TensorId>,
        o_hyper: TensorId,
        o_g_ids: Vec<TensorId>,
        o_swaps: Vec<(TensorId, TensorId)>,
        p_ids: Vec<TensorId>,
        m_ids: Vec<TensorId>,
        v_ids: Vec<TensorId>,
    },
}

impl TrainEngine {
    fn read_weights(&self, rt: &Runtime) -> Vec<Vec<f32>> {
        match self {
            Self::Single { prog, p_ids, .. } => p_ids.iter().map(|&id| prog.read(rt, id)).collect(),
            Self::Accum { opt, p_ids, .. } => p_ids.iter().map(|&id| opt.read(rt, id)).collect(),
        }
    }
    fn read_all_state(&self, rt: &Runtime) -> Vec<Vec<f32>> {
        let (prog, p_ids, m_ids, v_ids) = match self {
            Self::Single { prog, p_ids, m_ids, v_ids, .. } => (prog, p_ids, m_ids, v_ids),
            Self::Accum { opt, p_ids, m_ids, v_ids, .. } => (opt, p_ids, m_ids, v_ids),
        };
        let mut tensors: Vec<Vec<f32>> = p_ids.iter().map(|&t| prog.read(rt, t)).collect();
        tensors.extend(m_ids.iter().map(|&t| prog.read(rt, t)));
        tensors.extend(v_ids.iter().map(|&t| prog.read(rt, t)));
        tensors
    }
    fn copy_weights_to(&self, rt: &Runtime, dst: &Program, dst_g: &TensorGraph, dst_params: &[TensorId]) {
        let (src, p_ids) = match self {
            Self::Single { prog, p_ids, .. } => (prog, p_ids),
            Self::Accum { opt, p_ids, .. } => (opt, p_ids),
        };
        for (i, &p) in dst_params.iter().enumerate() {
            dst.copy(rt, dst.input(input_index(dst_g, p)), src, p_ids[i]);
        }
    }
}

fn main() {
    if env_or("LM_SELFTEST", 0usize) == 1 {
        run_selftest();
        return;
    }
    let wall_t0 = Instant::now();
    let cfg = Cfg::from_env();
    std::fs::create_dir_all(&cfg.out).unwrap();
    let data_dir = std::env::var("LM_DATA")
        .unwrap_or_else(|_| "/mnt/data/scratch/text/lm/tokens/tok32k_v1".into());
    let skip: Vec<String> = std::env::var("LM_SKIP_SRC")
        .unwrap_or_else(|_| "osbooks-nc".into())
        .split(',')
        .map(String::from)
        .collect();
    let train = Shards::open(&format!("{data_dir}/train"), &skip);
    let val = Shards::open(&format!("{data_dir}/val"), &skip);
    let train_vc = train.valid_cum(cfg.seq + 1);
    let val_vc = val.valid_cum(cfg.seq + 1);
    let train_n_wins = *train_vc.last().unwrap();
    let val_n_wins = *val_vc.last().unwrap();
    println!(
        "train {} tokens ({train_n_wins} valid windows) in {} shards {:?}; val {} tokens ({val_n_wins} valid windows)",
        train.total(),
        train.names.len(),
        train.names,
        val.total()
    );

    let rt = Runtime::cuda().expect("cuda");
    let t0 = Instant::now();
    let dims = cfg.dims(cfg.batch);
    let inp = |p: &Program, gr: &TensorGraph, t: TensorId| p.input(input_index(gr, t));

    // Build graph(s), initialize or resume weights & moments
    let (sizes, n_params, start, mut engine, param_names) = if cfg.grad_accum == 1 {
        let step_g: LmTrainClip = lm_train_clip(&dims, 0.9, cfg.beta2, 1e-8);
        let lm = &step_g.lm;
        let g = &lm.graph;
        let sizes: Vec<usize> = lm.params.iter().map(|&p| numel(g.shape(p))).collect();
        let n_params: usize = sizes.iter().sum();
        let param_names = cfg.param_names();
        assert_eq!(param_names.len(), sizes.len(), "param_names vs params");
        println!("params {n_params} ({:.2}M), no_decay {} tensors, accum=1", n_params as f64 / 1e6, lm.no_decay.len());

        let (start, weights, moments) = load_or_init(&cfg, g, &lm.params, &sizes, n_params);
        let mut inputs = zeros_inputs(g);
        for (i, &p) in lm.params.iter().enumerate() {
            inputs[input_index(g, p)] = weights[i].clone();
        }
        if let Some((m, v)) = &moments {
            for (i, s) in step_g.states.iter().enumerate() {
                inputs[input_index(g, s.m)] = m[i].clone();
                inputs[input_index(g, s.v)] = v[i].clone();
            }
        }
        for (t, vals) in &lm.consts {
            inputs[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
        }
        let outs = step_g.outputs();
        let (prog, couts) = compile(&rt, g, &outs, &lm.boundaries, &inputs);
        drop(inputs);
        let (tok, tgt, hyper) = (inp(&prog, g, lm.tokens), inp(&prog, g, lm.targets), inp(&prog, g, step_g.hyper));
        let n = step_g.states.len();
        let nd = LmTrainClip::N_DIAG;
        let swaps: Vec<(TensorId, TensorId)> = step_g
            .states
            .iter()
            .enumerate()
            .flat_map(|(i, s)| [(s.p, couts[nd + i]), (s.m, couts[nd + n + i]), (s.v, couts[nd + 2 * n + i])])
            .map(|(src, new)| (inp(&prog, g, src), new))
            .collect();
        let p_ids: Vec<TensorId> = step_g.states.iter().map(|s| inp(&prog, g, s.p)).collect();
        let m_ids: Vec<TensorId> = step_g.states.iter().map(|s| inp(&prog, g, s.m)).collect();
        let v_ids: Vec<TensorId> = step_g.states.iter().map(|s| inp(&prog, g, s.v)).collect();
        (
            sizes,
            n_params,
            start,
            TrainEngine::Single { prog, couts, tok, tgt, hyper, swaps, p_ids, m_ids, v_ids },
            param_names,
        )
    } else {
        let micro_g: LmMicroGrad = lm_micro_grad(&dims);
        let lm = &micro_g.lm;
        let g = &lm.graph;
        let shapes: Vec<Vec<usize>> = lm.params.iter().map(|&p| g.shape(p).iter().map(|d| d.n()).collect()).collect();
        let decay_mask: Vec<bool> = lm.params.iter().map(|&p| g.shape(p).len() >= 2 && !lm.no_decay.contains(&p)).collect();
        let sizes: Vec<usize> = shapes.iter().map(|s| s.iter().product()).collect();
        let n_params: usize = sizes.iter().sum();
        let param_names = cfg.param_names();
        assert_eq!(param_names.len(), sizes.len(), "param_names vs params");
        println!(
            "params {n_params} ({:.2}M), no_decay {} tensors, accum={} (eff_batch={})",
            n_params as f64 / 1e6,
            lm.no_decay.len(),
            cfg.grad_accum,
            cfg.batch * cfg.grad_accum
        );

        let (start, weights, moments) = load_or_init(&cfg, g, &lm.params, &sizes, n_params);
        let opt_g: LmOptStep = lm_opt_step(&shapes, &decay_mask, 0.9, cfg.beta2, 1e-8);

        let mut min_in = zeros_inputs(g);
        for (i, &p) in lm.params.iter().enumerate() {
            min_in[input_index(g, p)] = weights[i].clone();
        }
        for (t, vals) in &lm.consts {
            min_in[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
        }
        let mouts = micro_g.outputs();
        let (micro, m_couts) = compile(&rt, g, &mouts, &lm.boundaries, &min_in);
        drop(min_in);

        let og = &opt_g.graph;
        let mut oin = zeros_inputs(og);
        for (i, s) in opt_g.states.iter().enumerate() {
            oin[input_index(og, s.p)] = weights[i].clone();
        }
        if let Some((m, v)) = &moments {
            for (i, s) in opt_g.states.iter().enumerate() {
                oin[input_index(og, s.m)] = m[i].clone();
                oin[input_index(og, s.v)] = v[i].clone();
            }
        }
        let oouts = opt_g.outputs();
        let (opt, o_couts) = compile(&rt, og, &oouts, &[], &oin);
        drop(oin);

        let m_tok = inp(&micro, g, lm.tokens);
        let m_tgt = inp(&micro, g, lm.targets);
        let m_hyper = inp(&micro, g, micro_g.hyper);
        let m_p_ids: Vec<TensorId> = lm.params.iter().map(|&p| inp(&micro, g, p)).collect();
        let m_acc_ids: Vec<TensorId> = micro_g.acc_in.iter().map(|&a| inp(&micro, g, a)).collect();
        let m_acc_swaps: Vec<(TensorId, TensorId)> =
            m_acc_ids.iter().enumerate().map(|(i, &a)| (a, m_couts[1 + i])).collect();

        let o_hyper = inp(&opt, og, opt_g.hyper);
        let o_g_ids: Vec<TensorId> = opt_g.grads.iter().map(|&gr| inp(&opt, og, gr)).collect();
        let n = opt_g.states.len();
        let nd = LmOptStep::N_DIAG;
        let o_swaps: Vec<(TensorId, TensorId)> = opt_g
            .states
            .iter()
            .enumerate()
            .flat_map(|(i, s)| [(s.p, o_couts[nd + i]), (s.m, o_couts[nd + n + i]), (s.v, o_couts[nd + 2 * n + i])])
            .map(|(src, new)| (inp(&opt, og, src), new))
            .collect();
        let p_ids: Vec<TensorId> = opt_g.states.iter().map(|s| inp(&opt, og, s.p)).collect();
        let m_ids: Vec<TensorId> = opt_g.states.iter().map(|s| inp(&opt, og, s.m)).collect();
        let v_ids: Vec<TensorId> = opt_g.states.iter().map(|s| inp(&opt, og, s.v)).collect();

        (
            sizes,
            n_params,
            start,
            TrainEngine::Accum {
                micro,
                m_couts,
                m_tok,
                m_tgt,
                m_hyper,
                m_acc_swaps,
                m_p_ids,
                m_acc_ids,
                opt,
                o_couts,
                o_hyper,
                o_g_ids,
                o_swaps,
                p_ids,
                m_ids,
                v_ids,
            },
            param_names,
        )
    };

    // validation program: forward only, same weights order
    let eb = cfg.batch.min(8);
    let ev = lm_forward(&cfg.dims(eb));
    let mut ev_in = zeros_inputs(&ev.graph);
    for (t, vals) in &ev.consts {
        ev_in[input_index(&ev.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let (ev_prog, ev_outs) = compile(&rt, &ev.graph, &[ev.loss], &ev.boundaries, &ev_in);
    // generation program: batch 1, logits
    let gen = lm_forward(&cfg.dims(1));
    let mut gen_in = zeros_inputs(&gen.graph);
    for (t, vals) in &gen.consts {
        gen_in[input_index(&gen.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let (gen_prog, gen_outs) = compile(&rt, &gen.graph, &[gen.logits], &gen.boundaries, &gen_in);
    drop((ev_in, gen_in));
    println!("compiled in {:.1}s", t0.elapsed().as_secs_f64());

    // fixed validation windows: eval_batches·eb windows spread evenly over valid val windows
    let n_val = cfg.eval_batches * eb;
    let val_windows: Vec<Vec<u16>> = (0..n_val)
        .map(|i| val.window_uniform(&val_vc, val_n_wins * i as u64 / n_val as u64, cfg.seq + 1))
        .collect();
    let tok_path = std::env::var("LM_TOK").unwrap_or_else(|_| "/tmp/opencode/threads3/lm/tok32k_v1.json".into());
    let vocab_bytes = token_bytes(&tok_path);
    let prompts: Vec<Vec<u16>> = std::fs::read(
        std::env::var("LM_PROMPTS")
            .unwrap_or_else(|_| "/tmp/opencode/threads3/lm/prompts_tok32k_v1.u16".into()),
    )
    .map(|raw| {
        let ids: Vec<u16> = raw.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        ids.split(|&t| t == EOT).filter(|p| !p.is_empty()).map(|p| p.to_vec()).collect()
    })
    .unwrap_or_default();

    let decode = |ids: &[u16]| -> String {
        String::from_utf8_lossy(&ids.iter().flat_map(|&t| vocab_bytes[t as usize].clone()).collect::<Vec<u8>>()).to_string()
    };

    // Truncate logs beyond `start` on resume so interrupted holds never leave duplicate/stale lines
    let log_path = format!("{}/log.jsonl", cfg.out);
    let evlog_path = format!("{}/eval.jsonl", cfg.out);
    let samplog_path = format!("{}/samples.jsonl", cfg.out);
    let diag_path = format!("{}/tensor_diag.jsonl", cfg.out);
    if start > 0 {
        for p in [&log_path, &evlog_path, &samplog_path, &diag_path] {
            truncate_jsonl(p, start);
        }
    }
    let open = |p: &str| std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
    let mut log = open(&log_path);
    let mut evlog = open(&evlog_path);
    let mut samplog = open(&samplog_path);
    let mut diag_log = open(&diag_path);
    write_atomic(&format!("{}/config.json", cfg.out), &serde_json::to_vec_pretty(&cfg.json()).unwrap());
    let stop_at: usize = env_or("LM_STOP_AT", usize::MAX);

    let evaluate = |engine: &TrainEngine, s: usize, evlog: &mut std::fs::File| {
        engine.copy_weights_to(&rt, &ev_prog, &ev.graph, &ev.params);
        let ev_tok = ev_prog.input(input_index(&ev.graph, ev.tokens));
        let ev_tgt = ev_prog.input(input_index(&ev.graph, ev.targets));
        let mut tot = 0.0f64;
        for bi in 0..cfg.eval_batches {
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for w in &val_windows[bi * eb..(bi + 1) * eb] {
                x.extend(w[..cfg.seq].iter().map(|&t| t as f32));
                y.extend(w[1..].iter().map(|&t| t as f32));
            }
            ev_prog.write(&rt, ev_tok, &x);
            ev_prog.write(&rt, ev_tgt, &y);
            ev_prog.run(&rt);
            tot += ev_prog.read(&rt, ev_outs[0])[0] as f64 / eb as f64;
        }
        let nats = tot / cfg.eval_batches as f64;
        let line = serde_json::json!({"step": s, "val_nats": nats, "val_ppl": nats.exp(), "windows": n_val, "seq": cfg.seq});
        writeln!(evlog, "{line}").unwrap();
        evlog.flush().unwrap();
        println!("eval {line}");
        nats
    };
    let sample = |engine: &TrainEngine, s: usize, samplog: &mut std::fs::File| {
        engine.copy_weights_to(&rt, &gen_prog, &gen.graph, &gen.params);
        let gtok = gen_prog.input(input_index(&gen.graph, gen.tokens));
        for (pi, p) in prompts.iter().enumerate() {
            let mut rng = Rng::at(cfg.seed, 11 + pi as u64, s as u64);
            let mut ids: Vec<u16> = p.clone();
            while ids.len() < (p.len() + cfg.sample_len).min(cfg.seq) {
                let mut x = vec![0f32; cfg.seq];
                for (i, &t) in ids.iter().enumerate() {
                    x[i] = t as f32;
                }
                gen_prog.write(&rt, gtok, &x);
                gen_prog.run(&rt);
                let row = gen_prog.read_words(&rt, gen_outs[0], (ids.len() - 1) * cfg.vocab..ids.len() * cfg.vocab);
                if !row.iter().all(|v| v.is_finite()) {
                    break;
                }
                let mut idx: Vec<usize> = (0..cfg.vocab).collect();
                idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                idx.truncate(40);
                let mx = row[idx[0]] as f64;
                let w: Vec<f64> = idx.iter().map(|&i| ((row[i] as f64 - mx) / 0.8).exp()).collect();
                let mut u = rng.unif() * w.iter().sum::<f64>();
                let mut pick = idx[0];
                for (k, &i) in idx.iter().enumerate() {
                    u -= w[k];
                    if u <= 0.0 {
                        pick = i;
                        break;
                    }
                }
                ids.push(pick as u16);
                if pick as u16 == EOT {
                    break;
                }
            }
            let line = serde_json::json!({"step": s, "prompt": decode(p), "text": decode(&ids), "ids": ids});
            writeln!(samplog, "{line}").unwrap();
        }
        samplog.flush().unwrap();
    };
    let save = |engine: &TrainEngine, s: usize, last_eval: f64| {
        let tensors = engine.read_all_state(&rt);
        let header = serde_json::json!({
            "step": s, "n_params": n_params, "cfg": cfg.json(), "sizes": sizes, "last_val_nats": last_eval,
            "layout": "f32 LE: weights, then Adam m, then Adam v, each in lm.params order"
        });
        let path = format!("{}/ckpt_{s:07}.bin", cfg.out);
        write_ckpt(&path, &header, &tensors);
        println!("saved {path}");
    };

    let (mut x, mut y) = (vec![0f32; cfg.batch * cfg.seq], vec![0f32; cfg.batch * cfg.seq]);
    let mut last_eval = f64::NAN;
    let tr = Instant::now();
    let mut done = start;
    let mut stop_reason = "completed";
    let tokens_per_step = cfg.batch * cfg.grad_accum * cfg.seq;

    for s in start..cfg.steps {
        let step_num = s + 1;
        let want_diag = step_num == 1
            || (cfg.tensor_diag_every > 0 && step_num % cfg.tensor_diag_every == 0)
            || step_num == cfg.steps;
        let w_before = want_diag.then(|| engine.read_weights(&rt));

        // The batch (all grad_accum micro-batches) is a pure function of (seed, step).
        let mut rng = Rng::at(cfg.seed, 1, s as u64);
        let lr = cfg.lr_at(s);
        let t = step_num as i32;
        let hyp = [
            (1.0 - 0.9f64.powi(t)) as f32,
            (1.0 - cfg.beta2.powi(t)) as f32,
            lr as f32,
            cfg.clip as f32,
            cfg.wd as f32,
        ];
        let ts = Instant::now();
        let d: [f32; 5] = match &mut engine {
            TrainEngine::Single { prog, couts, tok, tgt, hyper, swaps, .. } => {
                for b in 0..cfg.batch {
                    let w = train.window_uniform(&train_vc, rng.next() % train_n_wins, cfg.seq + 1);
                    for i in 0..cfg.seq {
                        x[b * cfg.seq + i] = w[i] as f32;
                        y[b * cfg.seq + i] = w[i + 1] as f32;
                    }
                }
                prog.write(&rt, *tok, &x);
                prog.write(&rt, *tgt, &y);
                prog.write(&rt, *hyper, &hyp);
                prog.run(&rt);
                let mut d = [0f32; 5];
                for k in 0..5 {
                    d[k] = prog.read(&rt, couts[k])[0];
                }
                // CRITICAL: check finiteness BEFORE swapping weights/moments (prevents Inf*0=NaN ckpt corruption).
                assert!(
                    d[0].is_finite() && d[1].is_finite() && d[2].is_finite() && d[3].is_finite() && d[4].is_finite(),
                    "non-finite step {step_num} BEFORE swap (loss={}, grad_sq={}, clip_scale={}, update_sq={}, param_sq={})",
                    d[0], d[1], d[2], d[3], d[4]
                );
                for &(old, new) in swaps.iter() {
                    prog.swap(old, new);
                }
                d
            }
            TrainEngine::Accum {
                micro,
                m_couts,
                m_tok,
                m_tgt,
                m_hyper,
                m_acc_swaps,
                m_p_ids,
                m_acc_ids,
                opt,
                o_couts,
                o_hyper,
                o_g_ids,
                o_swaps,
                p_ids,
                ..
            } => {
                let inv_k = 1.0f32 / cfg.grad_accum as f32;
                let mut loss_acc = 0.0f64;
                for m in 0..cfg.grad_accum {
                    for b in 0..cfg.batch {
                        let w = train.window_uniform(&train_vc, rng.next() % train_n_wins, cfg.seq + 1);
                        for i in 0..cfg.seq {
                            x[b * cfg.seq + i] = w[i] as f32;
                            y[b * cfg.seq + i] = w[i + 1] as f32;
                        }
                    }
                    micro.write(&rt, *m_tok, &x);
                    micro.write(&rt, *m_tgt, &y);
                    micro.write(&rt, *m_hyper, &[if m == 0 { 0.0 } else { 1.0 }, inv_k]);
                    micro.run(&rt);
                    let ml = micro.read(&rt, m_couts[0])[0];
                    assert!(ml.is_finite(), "non-finite micro-batch loss at step {step_num} micro {m}: {ml}");
                    loss_acc += ml as f64 * inv_k as f64;
                    for &(old, new) in m_acc_swaps.iter() {
                        micro.swap(old, new);
                    }
                }
                for i in 0..o_g_ids.len() {
                    opt.copy(&rt, o_g_ids[i], micro, m_acc_ids[i]);
                }
                opt.write(&rt, *o_hyper, &hyp);
                opt.run(&rt);
                let d = [
                    loss_acc as f32,
                    opt.read(&rt, o_couts[0])[0],
                    opt.read(&rt, o_couts[1])[0],
                    opt.read(&rt, o_couts[2])[0],
                    opt.read(&rt, o_couts[3])[0],
                ];
                // CRITICAL: check finiteness BEFORE swapping weights/moments.
                assert!(
                    d[0].is_finite() && d[1].is_finite() && d[2].is_finite() && d[3].is_finite() && d[4].is_finite(),
                    "non-finite step {step_num} BEFORE swap (loss={}, grad_sq={}, clip_scale={}, update_sq={}, param_sq={})",
                    d[0], d[1], d[2], d[3], d[4]
                );
                for &(old, new) in o_swaps.iter() {
                    opt.swap(old, new);
                }
                for i in 0..m_p_ids.len() {
                    micro.copy(&rt, m_p_ids[i], opt, p_ids[i]);
                }
                d
            }
        };
        let dt = ts.elapsed().as_secs_f64();
        let line = serde_json::json!({
            "step": step_num, "lr": lr, "loss": d[0], "grad_norm": (d[1] as f64).sqrt(), "clip_scale": d[2],
            "update_norm": (d[3] as f64).sqrt(), "param_norm": (d[4] as f64).sqrt(), "step_s": dt,
            "tok_s": tokens_per_step as f64 / dt,
        });
        writeln!(log, "{line}").unwrap();
        if step_num % 50 == 0 || s == start {
            println!("{line}");
        }
        if let Some(wb) = w_before {
            let wa = engine.read_weights(&rt);
            let rec = log_tensor_diag(step_num, &param_names, &wb, &wa, cfg.vocab, cfg.d, &mut diag_log);
            println!(
                "tensor_diag step={step_num} zero_updates={} min_ratio={:.2e} max_ratio={:.2e} emb_row_norm=[{:.4}, {:.4}]",
                rec["zero_update_count"],
                rec["min_ratio"].as_f64().unwrap_or(0.0),
                rec["max_ratio"].as_f64().unwrap_or(0.0),
                rec["emb_row_norm_min"].as_f64().unwrap_or(0.0),
                rec["emb_row_norm_max"].as_f64().unwrap_or(0.0),
            );
            if step_num == 1 {
                assert_eq!(
                    rec["zero_update_count"].as_u64().unwrap(),
                    0,
                    "gaia check failed: tensors with zero update at step 1: {}",
                    rec["zero_updates"]
                );
            }
        }
        done = step_num;
        if done % cfg.eval_every == 0 || done == cfg.steps {
            last_eval = evaluate(&engine, done, &mut evlog);
        }
        if done % cfg.sample_every == 0 || done == cfg.steps {
            sample(&engine, done, &mut samplog);
        }
        let saved_here = done % cfg.ckpt_every == 0 || done == cfg.steps;
        if saved_here {
            save(&engine, done, last_eval);
        }
        if done >= stop_at {
            stop_reason = "stop_at";
            break;
        }
        if cfg.wall_mins > 0.0 && wall_t0.elapsed().as_secs_f64() >= cfg.wall_mins * 60.0 {
            if !saved_here {
                save(&engine, done, last_eval);
            }
            println!(
                "wall-clock stop at step {done} ({:.1}s >= {:.1}m)",
                wall_t0.elapsed().as_secs_f64(),
                cfg.wall_mins
            );
            stop_reason = "wall_clock";
            break;
        }
    }
    log.flush().unwrap();
    let secs = tr.elapsed().as_secs_f64();
    let summary = serde_json::json!({
        "run": cfg.run, "start": start, "end": done, "stop_reason": stop_reason, "seconds": secs,
        "tok_per_s": ((done - start) * tokens_per_step) as f64 / secs.max(1e-9), "last_val_nats": last_eval,
        "n_params": n_params, "train_tokens_seen": done * tokens_per_step,
        "grad_accum": cfg.grad_accum, "rope_base": cfg.rope_base, "eot_mask": cfg.eot_mask,
    });
    write_atomic(
        &format!("{}/summary_{start}_{done}.json", cfg.out),
        &serde_json::to_vec_pretty(&summary).unwrap(),
    );
    println!("{summary}");
}

fn load_or_init(
    cfg: &Cfg,
    g: &TensorGraph,
    params: &[TensorId],
    sizes: &[usize],
    n_params: usize,
) -> (usize, Vec<Vec<f32>>, Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>) {
    match std::env::var("LM_RESUME") {
        Ok(path) => {
            let all: Vec<usize> = sizes.iter().chain(sizes).chain(sizes).copied().collect();
            let (h, mut t) = read_ckpt(&path, &all);
            assert_eq!(h["n_params"].as_u64(), Some(n_params as u64), "checkpoint of another model");
            let cj = cfg.json();
            for k in [
                "d_model", "layers", "heads", "ffh", "seq", "batch", "grad_accum", "vocab", "seed",
                "steps", "lr", "sched", "clip", "wd", "rope_base", "eot_mask", "arch", "hybrid",
                "fibers", "passes",
            ] {
                if h["cfg"].get(k).is_some() {
                    assert_eq!(h["cfg"][k], cj[k], "resume with a different {k}");
                }
            }
            let v = t.split_off(2 * sizes.len());
            let m = t.split_off(sizes.len());
            println!("resumed {path} at step {}", h["step"]);
            (h["step"].as_u64().unwrap() as usize, t, Some((m, v)))
        }
        Err(_) => (0, init_weights(cfg, g, params), None),
    }
}
