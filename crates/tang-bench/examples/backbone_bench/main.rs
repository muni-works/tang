//! backbone-bench: NorMuon + QK-Norm + Value Residual + Gated 4:1 GQA (+ BlockAttnRes) on tang.
//!
//! Subcommands (argv[1] or BB_MODE env):
//!   selftest [out.json]   Phase 1 verification (a: NorMuon orth, b: f64-vs-CUDA parity + FD grad,
//!                         c: Cross-EOT zero-leak, d: Step-1 zero_update_count == 0)
//!   train                 Phase 2A/2B trainer on tok32k_v1 (supports BB_ARM=B0|B1|B2|B3|B4|P_125M)
//!   probe125m [out.json]  Phase 2B exact P_125M 20-microstep speed, VRAM & NorMuon opt_ms probe
//!   resumetest [out.json] Phase 2B bit-exact resume verification (20 straight vs 10 + resume + 10)

use std::io::Write;
use std::time::Instant;

use nalgebra::DMatrix;
use serde_json::{json, Value};
use tang_bench::ir_model::compile_with_barriers;
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};

mod ir;
use ir::{
    input_index, lm_forward, lm_micro_grad, lm_opt_step, lm_train_step, orth_selftest_graph,
    BackboneCfg, LmMicroGrad, LmOptStep, LmTrainStep, OptKind, OrthKind, ParamMeta, EOT,
    ROPE_BASE_DEFAULT,
};

/// Exact measured `tok32k_v1` validation bytes/token (`/tmp/opencode/threads3/lm/tok32k_v1_eval_val_all.json`).
const VAL_BYTES_PER_TOK: f64 = 4.253979090109625;

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn nats_to_bpc(nats: f64) -> f64 {
    nats / (std::f64::consts::LN_2 * VAL_BYTES_PER_TOK)
}

/// Deterministic splitmix64 RNG (exact same contract as `examples/lm/train.rs`).
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn at(seed: u64, stream: u64, step: u64) -> Self {
        let mut r = Rng(
            seed ^ stream.wrapping_mul(0xD1B54A32D192ED03)
                ^ step.wrapping_mul(0x9E3779B97F4A7C15),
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

/// Memory-mapped `.u16` token shards (exact `examples/lm/train.rs` `Shards::window_uniform`).
struct Shards {
    maps: Vec<memmap2::Mmap>,
    names: Vec<String>,
    cum: Vec<u64>,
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
                !skip
                    .iter()
                    .any(|s| !s.is_empty() && n.starts_with(s.as_str()))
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
        Shards {
            maps,
            names,
            cum,
            lens,
        }
    }
    fn total(&self) -> u64 {
        *self.cum.last().unwrap()
    }
    fn tok(&self, f: usize, i: usize) -> u16 {
        let m = &self.maps[f];
        u16::from_le_bytes([m[2 * i], m[2 * i + 1]])
    }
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
    fn window_uniform(&self, valid_cum: &[u64], widx: u64, len: usize) -> Vec<u16> {
        let f = valid_cum.partition_point(|&c| c <= widx) - 1;
        let start = (widx - valid_cum[f]) as usize;
        debug_assert!(start + len <= self.lens[f]);
        (start..start + len).map(|i| self.tok(f, i)).collect()
    }
}

// ─── Compiler & Helpers ─────────────────────────────────────────────────────

fn compile_no_stabilize(
    g: &TensorGraph,
    outputs: &[TensorId],
    barriers: &[TensorId],
) -> (TensorGraph, Vec<TensorId>) {
    let all: Vec<TensorId> = outputs.iter().chain(barriers).copied().collect();
    let (g, outs) = g.substitute_maps(&all);
    let (g, outs) = g.eliminate_common(&outs);
    let (g, outs) = g.merge_siblings(&outs);
    let (g, outs) = g.relayout(&outs);
    let (g, outs) = g.merge_reduce_dims(&outs);
    let (g, outs) = g.split_reduce_dims(&outs);
    let (mut g, mut outs) = (g, outs);
    g.schedule_auto(&outs);
    outs.truncate(outputs.len());
    (g, outs)
}

fn compile_prog(
    rt: &Runtime,
    g: &TensorGraph,
    outs: &[TensorId],
    barriers: &[TensorId],
    inputs: &[Vec<f32>],
    native: bool,
    use_stabilize: bool,
) -> (Program, Vec<TensorId>) {
    let (cg, couts) = if use_stabilize {
        compile_with_barriers(g, outs, barriers)
    } else {
        compile_no_stabilize(g, outs, barriers)
    };
    let program = cg.to_cuda_with(&couts, native);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    (Program::new(rt, program, &refs), couts)
}

fn zeros_inputs_f32(g: &TensorGraph) -> Vec<Vec<f32>> {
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

fn zeros_inputs_f64(g: &TensorGraph) -> Vec<Vec<f64>> {
    let mut v: Vec<Vec<f64>> = Vec::new();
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

fn init_weights(metas: &[ParamMeta], layers: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::at(seed, 7, 0);
    let resid_std = 0.02 / (2.0 * layers as f64).sqrt();
    let mut out = Vec::with_capacity(metas.len());
    for m in metas {
        let n: usize = m.shape.iter().product();
        let v: Vec<f32> = if m.name == "emb" {
            (0..n).map(|_| (0.02 * rng.normal()) as f32).collect()
        } else if m.name == "final_norm"
            || m.name.ends_with(".rms1")
            || m.name.ends_with(".rms2")
            || m.name.ends_with(".q_norm")
            || m.name.ends_with(".k_norm")
        {
            vec![1.0f32; n]
        } else if m.name.ends_with(".val_res_logit") {
            vec![-2.0f32; n]
        } else if m.name.ends_with(".ar_attn")
            || m.name.ends_with(".ar_mlp")
            || m.name == "ar_final"
        {
            vec![0.0f32; n]
        } else if m.is_resid_out {
            (0..n).map(|_| (resid_std * rng.normal()) as f32).collect()
        } else {
            (0..n).map(|_| (0.02 * rng.normal()) as f32).collect()
        };
        out.push(v);
    }
    out
}

fn write_atomic(path: &str, bytes: &[u8]) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = format!("{path}.tmp");
    let mut f = std::fs::File::create(&tmp).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
    drop(f);
    std::fs::rename(&tmp, path).unwrap();
}

fn truncate_jsonl(path: &str, max_step: usize) {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return;
    };
    let mut kept = String::with_capacity(raw.len());
    let mut dropped = 0usize;
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(line) {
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

fn write_ckpt(path: &str, header: &Value, tensors: &[Vec<f32>]) {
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
    write_atomic(
        &format!("{path}.json"),
        &serde_json::to_vec_pretty(header).unwrap(),
    );
}

fn read_ckpt(path: &str, sizes: &[usize]) -> (Value, Vec<Vec<f32>>) {
    let header: Value =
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
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = x as f64 - y as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn rel_err_f64(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    if den > 1e-12 {
        num / den
    } else {
        num
    }
}

fn query_self_vram_mib() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut sum = 0u64;
    let mut found = false;
    for line in txt.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() == 2 && parts[0] == pid {
            if let Ok(m) = parts[1].parse::<u64>() {
                sum += m;
                found = true;
            }
        }
    }
    found.then_some(sum)
}

fn log_tensor_diag(
    step: usize,
    metas: &[ParamMeta],
    w_before: &[Vec<f32>],
    w_after: &[Vec<f32>],
    vocab: usize,
    d: usize,
    diag_log: Option<&mut std::fs::File>,
) -> Value {
    let mut rows = Vec::with_capacity(metas.len());
    let mut zero_updates = Vec::new();
    let mut min_ratio = f64::INFINITY;
    let mut max_ratio = 0.0f64;
    for (i, meta) in metas.iter().enumerate() {
        let wn = l2_norm(&w_before[i]);
        let dwn = diff_l2_norm(&w_after[i], &w_before[i]);
        let ratio = if wn > 0.0 { dwn / wn } else { 0.0 };
        if dwn == 0.0 {
            zero_updates.push(meta.name.clone());
        }
        if wn > 0.0 {
            min_ratio = min_ratio.min(ratio);
            max_ratio = max_ratio.max(ratio);
        }
        rows.push(json!({
            "name": meta.name,
            "shape": meta.shape,
            "n": w_before[i].len(),
            "w_norm": wn,
            "dw_norm": dwn,
            "ratio": ratio,
        }));
    }
    let emb = &w_after[0];
    let mut emb_min = f64::INFINITY;
    let mut emb_max = 0.0f64;
    for r in 0..vocab {
        let rn = l2_norm(&emb[r * d..(r + 1) * d]);
        emb_min = emb_min.min(rn);
        emb_max = emb_max.max(rn);
    }
    let rec = json!({
        "step": step,
        "n_tensors": metas.len(),
        "zero_update_count": zero_updates.len(),
        "zero_updates": zero_updates,
        "min_ratio": min_ratio,
        "max_ratio": max_ratio,
        "emb_row_norm_min": emb_min,
        "emb_row_norm_max": emb_max,
        "tensors": rows,
    });
    if let Some(f) = diag_log {
        writeln!(f, "{rec}").unwrap();
        f.flush().unwrap();
    }
    rec
}

// ─── Config & Schedules ─────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct RunCfg {
    arm: String,
    run: String,
    out: String,
    vocab: usize,
    d: usize,
    layers: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    ffh: usize,
    qk_norm: bool,
    val_res: bool,
    gated_attn: bool,
    attn_res_blocks: usize,
    ar_sparse: bool,
    ar_barriers: bool,
    opt: OptKind,
    orth: OrthKind,
    opt_native: bool,
    use_stabilize: bool,
    sched: String,
    wsd_decay: f64,
    lr: f64,
    adam_lr: f64,
    minlr: f64,
    warmup: usize,
    clip: f64,
    wd: f64,
    beta1: f64,
    beta2: f64,
    muon_mu: f64,
    seq: usize,
    batch: usize,
    grad_accum: usize,
    steps: usize,
    seed: u64,
    rope_base: f64,
    eot_mask: bool,
    eval_every: usize,
    eval_tokens: usize,
    eval_final_tokens: usize,
    ckpt_every: usize,
    wall_mins: f64,
    tensor_diag_every: usize,
}

impl RunCfg {
    fn from_env() -> Self {
        let arm = env_str("BB_ARM", "B2");
        // Defaults per preset arm (can be overridden by any individual BB_* env var)
        let (d_layers, d_d, d_hq, d_hkv, d_ff, d_qk, d_vr, d_ga, d_ar, d_opt, d_sched, d_seq, d_b, d_acc, d_lr, d_adam_lr) =
            match arm.as_str() {
                "B0" | "B0_mha_adamw" => (8, 256, 4, 4, 704, false, false, false, 0, "adamw", "cos", 256, 8, 1, 1e-3, 0.0),
                "B1" | "B1_deep_gqa4to1" => (12, 256, 4, 1, 480, false, false, false, 0, "adamw", "cos", 256, 8, 1, 1e-3, 0.0),
                "B2" | "B2_modern_attn" => (12, 256, 4, 1, 480, true, true, true, 0, "adamw", "cos", 256, 8, 1, 1e-3, 0.0),
                "B3" | "B3_normuon_wsd" => (12, 256, 4, 1, 480, true, true, true, 0, "normuon", "wsd", 256, 8, 1, 6e-3, 2e-3),
                "B4" | "B4_attnres" => (12, 256, 4, 1, 480, true, true, true, 4, "normuon", "wsd", 256, 8, 1, 6e-3, 2e-3),
                "P_125M" => (20, 768, 12, 3, 1536, true, true, true, 0, "normuon", "wsd", 1024, 4, 16, 6e-3, 2e-3),
                _ => (12, 256, 4, 1, 480, true, true, true, 0, "adamw", "cos", 256, 8, 1, 1e-3, 0.0),
            };

        let run = env_str("BB_RUN", &arm);
        let out = env_str(
            "BB_OUT",
            &format!("/tmp/opencode/threads3/backbone_bench/runs/{run}"),
        );
        let opt_s = env_str("BB_OPT", d_opt);
        let opt = match opt_s.as_str() {
            "normuon" | "muon" => OptKind::NorMuon,
            _ => OptKind::AdamW,
        };
        let orth_s = env_str("BB_ORTH", "ps2_55");
        let orth = match orth_s.as_str() {
            "pe5" | "polar_express" => OrthKind::Pe5,
            _ => OrthKind::Ps255,
        };
        let lr = env_or("BB_LR", d_lr);
        let adam_lr_env: f64 = env_or("BB_ADAM_LR", d_adam_lr);
        let adam_lr = if adam_lr_env > 0.0 { adam_lr_env } else { lr };
        let grad_accum: usize = env_or("BB_ACCUM", env_or("LM_ACCUM", d_acc));
        assert!(grad_accum >= 1, "BB_ACCUM must be >= 1");

        RunCfg {
            arm,
            run,
            out,
            vocab: env_or("BB_VOCAB", 32000),
            d: env_or("BB_DIM", d_d),
            layers: env_or("BB_LAYERS", d_layers),
            n_q_heads: env_or("BB_Q_HEADS", d_hq),
            n_kv_heads: env_or("BB_KV_HEADS", d_hkv),
            ffh: env_or("BB_FFH", d_ff),
            qk_norm: env_or("BB_QK_NORM", if d_qk { 1usize } else { 0 }) != 0,
            val_res: env_or("BB_VAL_RES", if d_vr { 1usize } else { 0 }) != 0,
            gated_attn: env_or("BB_GATED_ATTN", if d_ga { 1usize } else { 0 }) != 0,
            attn_res_blocks: env_or("BB_ATTN_RES_BLOCKS", d_ar),
            ar_sparse: env_or("BB_AR_SPARSE", 0usize) != 0,
            ar_barriers: env_or("BB_AR_BARRIERS", 0usize) != 0,
            opt,
            orth,
            opt_native: env_or("BB_OPT_NATIVE", 1usize) != 0,
            use_stabilize: env_or("BB_NO_STABILIZE", 0usize) == 0,
            sched: env_str("BB_SCHED", d_sched),
            wsd_decay: env_or("BB_WSD_DECAY", 0.2),
            lr,
            adam_lr,
            minlr: env_or("BB_MINLR", 0.1),
            warmup: env_or("BB_WARMUP", 100),
            clip: env_or("BB_CLIP", 1.0),
            wd: env_or("BB_WD", 0.1),
            beta1: env_or("BB_BETA1", 0.9),
            beta2: env_or("BB_BETA2", 0.95),
            muon_mu: env_or("BB_MUON_MU", 0.95),
            seq: env_or("BB_SEQ", d_seq),
            batch: env_or("BB_BATCH", d_b),
            grad_accum,
            steps: env_or("BB_STEPS", 3000),
            seed: env_or("BB_SEED", 1),
            rope_base: env_or("BB_ROPE_BASE", ROPE_BASE_DEFAULT),
            eot_mask: env_or("BB_EOT_MASK", 1usize) != 0,
            eval_every: env_or("BB_EVAL", 250),
            eval_tokens: env_or("BB_EVAL_TOKENS", 262_144),
            eval_final_tokens: env_or("BB_EVAL_FINAL_TOKENS", 2_000_000),
            ckpt_every: env_or("BB_CKPT", 0),
            wall_mins: env_or("BB_WALL_MINS", 0.0),
            tensor_diag_every: env_or("BB_TENSOR_DIAG", 0),
        }
    }

    fn backbone(&self, batch: usize) -> BackboneCfg {
        BackboneCfg {
            vocab: self.vocab,
            d_model: self.d,
            layers: self.layers,
            n_q_heads: self.n_q_heads,
            n_kv_heads: self.n_kv_heads,
            ffh: self.ffh,
            seq: self.seq,
            batch,
            rope_base: self.rope_base,
            eot: self.eot_mask.then_some(EOT),
            qk_norm: self.qk_norm,
            val_res: self.val_res,
            gated_attn: self.gated_attn,
            attn_res_blocks: self.attn_res_blocks,
            ar_sparse: self.ar_sparse,
            ar_barriers: self.ar_barriers,
        }
    }

    /// Schedule multiplier in `[minlr, 1.0]` (linear warmup, then cosine OR `1 - sqrt` WSD).
    fn sched_mult(&self, s: usize) -> f64 {
        if s < self.warmup {
            return (s + 1) as f64 / self.warmup.max(1) as f64;
        }
        let lo = self.minlr;
        if self.sched == "wsd" {
            let start = ((1.0 - self.wsd_decay) * self.steps as f64) as usize;
            if s < start {
                return 1.0;
            }
            let p = ((s - start) as f64 / (self.steps.saturating_sub(start)).max(1) as f64)
                .clamp(0.0, 1.0);
            // `1 - sqrt` WSD cooldown
            return lo + (1.0 - lo) * (1.0 - p.sqrt());
        }
        let f = ((s - self.warmup) as f64 / (self.steps.saturating_sub(self.warmup)).max(1) as f64)
            .clamp(0.0, 1.0);
        lo + (1.0 - lo) * 0.5 * (1.0 + (std::f64::consts::PI * f).cos())
    }

    fn lr_at(&self, s: usize) -> (f64, f64) {
        let m = self.sched_mult(s);
        (self.lr * m, self.adam_lr * m)
    }

    fn json(&self) -> Value {
        json!({
            "arm": self.arm,
            "run": self.run,
            "vocab": self.vocab,
            "d_model": self.d,
            "layers": self.layers,
            "n_q_heads": self.n_q_heads,
            "n_kv_heads": self.n_kv_heads,
            "head_dim": self.d / self.n_q_heads,
            "ffh": self.ffh,
            "qk_norm": self.qk_norm,
            "val_res": self.val_res,
            "gated_attn": self.gated_attn,
            "attn_res_blocks": self.attn_res_blocks,
            "ar_sparse": self.ar_sparse,
            "ar_barriers": self.ar_barriers,
            "opt": format!("{:?}", self.opt),
            "orth": format!("{:?}", self.orth),
            "opt_native": self.opt_native,
            "use_stabilize": self.use_stabilize,
            "sched": self.sched,
            "wsd_decay": self.wsd_decay,
            "lr": self.lr,
            "adam_lr": self.adam_lr,
            "minlr": self.minlr,
            "warmup": self.warmup,
            "clip": self.clip,
            "wd": self.wd,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "muon_mu": self.muon_mu,
            "seq": self.seq,
            "batch": self.batch,
            "grad_accum": self.grad_accum,
            "eff_batch": self.batch * self.grad_accum,
            "steps": self.steps,
            "seed": self.seed,
            "rope_base": self.rope_base,
            "eot_mask": self.eot_mask,
            "tied_emb": true,
        })
    }
}

// ─── Phase 1 Selftest Suite ─────────────────────────────────────────────────

/// Generate deterministic ill-conditioned matrix `U * diag(s) * V^T` of shape `[r, c]`
/// with singular values spaced geometrically from `1.0` down to `1.0 / cond`.
fn make_ill_conditioned(r: usize, c: usize, cond: f64, seed: u64) -> Vec<f32> {
    let mut rng = Rng::at(seed, 31, (r * 1009 + c) as u64);
    let k = r.min(c);
    let a = DMatrix::from_fn(r, k, |_, _| rng.normal());
    let b = DMatrix::from_fn(c, k, |_, _| rng.normal());
    let u = a.qr().q(); // [r, k] orthonormal columns
    let v = b.qr().q(); // [c, k] orthonormal columns
    let mut s_diag = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        let t = if k > 1 { i as f64 / (k - 1) as f64 } else { 0.0 };
        s_diag[(i, i)] = cond.powf(-t);
    }
    let m = u * s_diag * v.transpose(); // [r, c]
    let mut flat = Vec::with_capacity(r * c);
    for i in 0..r {
        for j in 0..c {
            flat.push(m[(i, j)] as f32);
        }
    }
    flat
}

fn check_a_normuon_orth(rt: &Runtime) -> Value {
    println!("\n=== [Check (a)] NorMuon Orthogonalization (PS2-55 & PE5, FP32 & TC) ===");
    let shapes = [(256usize, 256usize), (64, 256), (512, 256)];
    let mut rows = Vec::new();
    let mut all_pass = true;

    for &(r, c) in &shapes {
        let k = r.min(c);
        for &cond in &[100.0f64, 1000.0f64] {
            let mat = make_ill_conditioned(r, c, cond, 42);
            for (orth_name, orth) in [("ps2_55", OrthKind::Ps255), ("pe5", OrthKind::Pe5)] {
                for native in [false, true] {
                    let (g, u, out, barriers) = orth_selftest_graph(r, c, orth);
                    let mut ins = zeros_inputs_f32(&g);
                    ins[input_index(&g, u)] = mat.clone();
                    let (prog, couts) = compile_prog(rt, &g, &[out], &barriers, &ins, native, false);
                    prog.run(rt);
                    let got = prog.read(rt, couts[0]);
                    let nan_inf = got.iter().filter(|x| !x.is_finite()).count();

                    let dm = DMatrix::from_row_iterator(r, c, got.iter().map(|&x| x as f64));
                    let sv = dm.clone().svd(false, false).singular_values;
                    let sv_min = sv.iter().copied().fold(f64::INFINITY, f64::min);
                    let sv_max = sv.iter().copied().fold(0.0f64, f64::max);
                    let sv_mean = sv.iter().sum::<f64>() / k as f64;
                    let gram = if r <= c {
                        &dm * dm.transpose()
                    } else {
                        dm.transpose() * &dm
                    };
                    let eye_k = DMatrix::<f64>::identity(k, k);
                    let diff = gram - eye_k;
                    let frob_err = diff.norm();
                    let rms_err = frob_err / (k as f64).sqrt();
                    // On cond=100, singular values must sit cleanly near 1.0 ([0.80, 1.20]);
                    // on cond=1000 (s_min/||M||_F < 1e-3), 0 NaN/Inf and max sv <= 1.20.
                    let ok = nan_inf == 0
                        && sv_max <= 1.20
                        && (if cond <= 100.0 { sv_min >= 0.80 } else { sv_min >= 0.15 });
                    if !native && !ok {
                        all_pass = false;
                    }
                    println!(
                        "  [{r:3}x{c:<3}] cond={cond:4.0} {orth_name:6} native={:<5}: sv=[{sv_min:.4}, {sv_max:.4}] mean={sv_mean:.4} ||G-I||_F={frob_err:.4} rms={rms_err:.4} nan_inf={nan_inf} ok={ok}",
                        native
                    );
                    rows.push(json!({
                        "shape": [r, c],
                        "cond": cond,
                        "orth": orth_name,
                        "native_tc": native,
                        "sv_min": sv_min,
                        "sv_max": sv_max,
                        "sv_mean": sv_mean,
                        "gram_frob_err": frob_err,
                        "gram_rms_err": rms_err,
                        "nan_inf_count": nan_inf,
                        "pass": ok,
                    }));
                }
            }
        }
    }
    println!("  [Check (a)] PASS = {all_pass}");
    json!({
        "pass": all_pass,
        "cases": rows,
    })
}

fn check_b_parity_and_grads(rt: &Runtime) -> Value {
    println!("\n=== [Check (b)] f64 Interpreter vs CUDA Parity + Finite-Diff Grads + Accum ===");
    let cfg = BackboneCfg {
        vocab: 64,
        d_model: 32,
        layers: 4,
        n_q_heads: 4,
        n_kv_heads: 1, // 4:1 GQA, head_dim = 8
        ffh: 48,
        seq: 16,
        batch: 2,
        rope_base: ROPE_BASE_DEFAULT,
        eot: Some(60),
        qk_norm: true,
        val_res: true,
        gated_attn: true,
        attn_res_blocks: 2, // 2 blocks of 2 layers
        ar_sparse: env_or("BB_AR_SPARSE", 0usize) != 0,
        ar_barriers: env_or("BB_AR_BARRIERS", 0usize) != 0,
    };

    let step = lm_train_step(&cfg, OptKind::NorMuon, OrthKind::Ps255, 0.9, 0.95, 0.95, 1e-8);
    let lm = &step.lm;
    let g = &lm.graph;
    let w0 = init_weights(&lm.metas, cfg.layers, 3);
    let mut rng = Rng::at(1234, 5, 0);
    let mut toks: Vec<f32> = (0..cfg.batch * cfg.seq)
        .map(|_| (rng.next() % 58) as f32)
        .collect();
    // Insert EOT separators inside both sequences
    toks[5] = 60.0;
    toks[cfg.seq + 9] = 60.0;
    let tgts: Vec<f32> = (0..cfg.batch * cfg.seq)
        .map(|_| (rng.next() % 58) as f32)
        .collect();
    let hyp = [0.1f32, 0.05f32, 6e-3f32, 1.0f32, 0.1f32, 2e-3f32];

    let mut ins_f32 = zeros_inputs_f32(g);
    let mut ins_f64 = zeros_inputs_f64(g);
    for (i, &p) in lm.params.iter().enumerate() {
        let k = input_index(g, p);
        ins_f32[k] = w0[i].clone();
        ins_f64[k] = w0[i].iter().map(|&x| x as f64).collect();
    }
    for (t, vals) in &lm.consts {
        let k = input_index(g, *t);
        ins_f32[k] = vals.iter().map(|&x| x as f32).collect();
        ins_f64[k] = vals.iter().map(|&x| (x as f32) as f64).collect();
    }
    ins_f32[input_index(g, lm.tokens)] = toks.clone();
    ins_f64[input_index(g, lm.tokens)] = toks.iter().map(|&x| x as f64).collect();
    ins_f32[input_index(g, lm.targets)] = tgts.clone();
    ins_f64[input_index(g, lm.targets)] = tgts.iter().map(|&x| x as f64).collect();
    ins_f32[input_index(g, step.hyper)] = hyp.to_vec();
    ins_f64[input_index(g, step.hyper)] = hyp.iter().map(|&x| x as f64).collect();

    let mut outs = vec![step.mean_loss, lm.logits, step.grad_sq, step.update_sq];
    outs.extend_from_slice(&step.grads);
    outs.extend(step.states.iter().map(|s| s.p2));

    let t0 = Instant::now();
    let got_f64 = g.eval(&ins_f64, &outs);
    println!(
        "  f64 interpreter eval ({} param tensors, full NorMuon+BlockAttnRes step): {:.2}s",
        lm.params.len(),
        t0.elapsed().as_secs_f64()
    );

    let (prog_fp32, couts_fp32) = compile_prog(rt, g, &outs, &lm.boundaries, &ins_f32, false, true);
    prog_fp32.run(rt);
    let got_cuda: Vec<Vec<f64>> = couts_fp32
        .iter()
        .map(|&o| prog_fp32.read(rt, o).into_iter().map(|x| x as f64).collect())
        .collect();
    drop(prog_fp32);

    let loss_rel = (got_f64[0][0] - got_cuda[0][0]).abs() / got_f64[0][0].abs().max(1e-12);
    let logits_rel = rel_err_f64(&got_cuda[1], &got_f64[1]);
    let n_p = lm.params.len();
    let mut worst_grad_rel = 0.0f64;
    let mut worst_grad_name = String::new();
    let mut worst_p2_rel = 0.0f64;
    let mut worst_p2_name = String::new();
    for (i, meta) in lm.metas.iter().enumerate() {
        let eg = rel_err_f64(&got_cuda[4 + i], &got_f64[4 + i]);
        if eg > worst_grad_rel {
            worst_grad_rel = eg;
            worst_grad_name = meta.name.clone();
        }
        let ep = rel_err_f64(&got_cuda[4 + n_p + i], &got_f64[4 + n_p + i]);
        if ep > worst_p2_rel {
            worst_p2_rel = ep;
            worst_p2_name = meta.name.clone();
        }
    }
    println!(
        "  f64 vs CUDA (FP32, stabilize=true): loss_rel={loss_rel:.3e}, logits_rel={logits_rel:.3e}, worst_grad_rel={worst_grad_rel:.3e} ({worst_grad_name}), worst_p2_rel={worst_p2_rel:.3e} ({worst_p2_name})"
    );

    // Central finite-difference gradient check across EVERY parameter tensor on f64 interpreter
    // (explicitly verifies tied emb gradient = demb_head + onehot^T @ dh0, QK-Norm, ValRes, GatedAttn, BlockAttnRes!)
    let lm_fwd = lm_forward(&cfg);
    let mut ins_fwd = zeros_inputs_f64(&lm_fwd.graph);
    for (i, &p) in lm_fwd.params.iter().enumerate() {
        ins_fwd[input_index(&lm_fwd.graph, p)] = w0[i].iter().map(|&x| x as f64).collect();
    }
    for (t, vals) in &lm_fwd.consts {
        ins_fwd[input_index(&lm_fwd.graph, *t)] = vals.iter().map(|&x| (x as f32) as f64).collect();
    }
    ins_fwd[input_index(&lm_fwd.graph, lm_fwd.tokens)] = toks.iter().map(|&x| x as f64).collect();
    ins_fwd[input_index(&lm_fwd.graph, lm_fwd.targets)] = tgts.iter().map(|&x| x as f64).collect();

    let eps = 1e-5;
    let mut fd_max_rel = 0.0f64;
    let mut fd_worst_name = String::new();
    let mut fd_checked = 0usize;
    for (pi, meta) in lm.metas.iter().enumerate() {
        let p_in = input_index(&lm_fwd.graph, lm_fwd.params[pi]);
        let grad_ad = &got_f64[4 + pi];
        // Pick coordinate with largest |grad_ad|
        let (best_k, _) = grad_ad
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let orig = ins_fwd[p_in][best_k];
        ins_fwd[p_in][best_k] = orig + eps;
        let lp = lm_fwd.graph.eval(&ins_fwd, &[lm_fwd.loss])[0][0];
        ins_fwd[p_in][best_k] = orig - eps;
        let lm_v = lm_fwd.graph.eval(&ins_fwd, &[lm_fwd.loss])[0][0];
        ins_fwd[p_in][best_k] = orig;
        let fd = (lp - lm_v) / (2.0 * eps);
        let ad = grad_ad[best_k];
        let err = (fd - ad).abs() / ad.abs().max(fd.abs()).max(1e-6);
        if err > fd_max_rel {
            fd_max_rel = err;
            fd_worst_name = meta.name.clone();
        }
        fd_checked += 1;
    }
    println!(
        "  Finite-diff grad check ({fd_checked} tensors incl. tied emb): max_rel={fd_max_rel:.3e} (worst: {fd_worst_name})"
    );

    // Also verify grad_accum equivalence with NorMuon: batch=1, accum=2 vs batch=2, accum=1 (eot=None for exact token count/microbatch)
    let mut cfg_acc = cfg.clone();
    cfg_acc.eot = None;
    let single_g = lm_train_step(&cfg_acc, OptKind::NorMuon, OrthKind::Ps255, 0.9, 0.95, 0.95, 1e-8);
    let mut sin = zeros_inputs_f32(&single_g.lm.graph);
    for (i, &p) in single_g.lm.params.iter().enumerate() {
        sin[input_index(&single_g.lm.graph, p)] = w0[i].clone();
    }
    for (t, vals) in &single_g.lm.consts {
        sin[input_index(&single_g.lm.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    sin[input_index(&single_g.lm.graph, single_g.lm.tokens)] = toks.clone();
    sin[input_index(&single_g.lm.graph, single_g.lm.targets)] = tgts.clone();
    sin[input_index(&single_g.lm.graph, single_g.hyper)] = hyp.to_vec();
    let souts = single_g.outputs();
    let (sprog, scouts) = compile_prog(rt, &single_g.lm.graph, &souts, &single_g.lm.boundaries, &sin, false, true);
    sprog.run(rt);
    let s_loss = sprog.read(rt, scouts[0])[0] as f64;
    let s_p2: Vec<Vec<f64>> = (0..n_p)
        .map(|i| sprog.read(rt, scouts[LmTrainStep::N_DIAG + i]).into_iter().map(|x| x as f64).collect())
        .collect();
    drop(sprog);

    let mut cfg_m = cfg_acc.clone();
    cfg_m.batch = 1;
    let micro_g = lm_micro_grad(&cfg_m);
    let opt_g = lm_opt_step(&micro_g.lm.metas, OptKind::NorMuon, OrthKind::Ps255, 0.9, 0.95, 0.95, 1e-8);
    let mut min_in = zeros_inputs_f32(&micro_g.lm.graph);
    for (i, &p) in micro_g.lm.params.iter().enumerate() {
        min_in[input_index(&micro_g.lm.graph, p)] = w0[i].clone();
    }
    for (t, vals) in &micro_g.lm.consts {
        min_in[input_index(&micro_g.lm.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let mouts = micro_g.outputs();
    let (mut mprog, mcouts) = compile_prog(rt, &micro_g.lm.graph, &mouts, &micro_g.lm.boundaries, &min_in, false, true);
    let mut oin = zeros_inputs_f32(&opt_g.graph);
    for (i, s) in opt_g.states.iter().enumerate() {
        oin[input_index(&opt_g.graph, s.p)] = w0[i].clone();
    }
    let oouts = opt_g.outputs();
    let (oprog, ocouts) = compile_prog(rt, &opt_g.graph, &oouts, &opt_g.barriers, &oin, false, false);
    let m_swaps: Vec<(TensorId, TensorId)> = micro_g
        .acc_in
        .iter()
        .enumerate()
        .map(|(i, &a)| (mprog.input(input_index(&micro_g.lm.graph, a)), mcouts[1 + i]))
        .collect();
    let mut m_loss = 0.0f64;
    for m in 0..2 {
        mprog.write(rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.lm.tokens)), &toks[m * cfg.seq..(m + 1) * cfg.seq]);
        mprog.write(rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.lm.targets)), &tgts[m * cfg.seq..(m + 1) * cfg.seq]);
        mprog.write(rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.hyper)), &[if m == 0 { 0.0 } else { 1.0 }, 0.5]);
        mprog.run(rt);
        m_loss += mprog.read(rt, mcouts[0])[0] as f64 * 0.5;
        for &(old, new) in &m_swaps {
            mprog.swap(old, new);
        }
    }
    for (i, &og) in opt_g.grads.iter().enumerate() {
        oprog.copy(
            rt,
            oprog.input(input_index(&opt_g.graph, og)),
            &mprog,
            mprog.input(input_index(&micro_g.lm.graph, micro_g.acc_in[i])),
        );
    }
    oprog.write(rt, oprog.input(input_index(&opt_g.graph, opt_g.hyper)), &hyp);
    oprog.run(rt);
    let mut acc_max_p2_rel = 0.0f64;
    for i in 0..n_p {
        let op: Vec<f64> = oprog.read(rt, ocouts[LmOptStep::N_DIAG + i]).into_iter().map(|x| x as f64).collect();
        acc_max_p2_rel = acc_max_p2_rel.max(rel_err_f64(&op, &s_p2[i]));
    }
    let acc_loss_rel = (s_loss - m_loss).abs() / s_loss.abs().max(1e-12);
    println!(
        "  grad_accum(1x2 vs 2x1 with NorMuon): loss_rel={acc_loss_rel:.3e}, max_p2_rel={acc_max_p2_rel:.3e}"
    );

    let pass = loss_rel <= 1e-4
        && logits_rel <= 1e-4
        && worst_grad_rel <= 1e-4
        && worst_p2_rel <= 1e-4
        && fd_max_rel <= 1e-4
        && acc_loss_rel <= 1e-4
        && acc_max_p2_rel <= 1e-4;
    println!("  [Check (b)] PASS = {pass}");
    json!({
        "pass": pass,
        "threshold": 1e-4,
        "f64_vs_cuda_loss_rel": loss_rel,
        "f64_vs_cuda_logits_rel": logits_rel,
        "f64_vs_cuda_worst_grad_rel": worst_grad_rel,
        "f64_vs_cuda_worst_grad_param": worst_grad_name,
        "f64_vs_cuda_worst_p2_rel": worst_p2_rel,
        "f64_vs_cuda_worst_p2_param": worst_p2_name,
        "finite_diff_tensors_checked": fd_checked,
        "finite_diff_max_rel": fd_max_rel,
        "finite_diff_worst_param": fd_worst_name,
        "grad_accum_loss_rel": acc_loss_rel,
        "grad_accum_max_p2_rel": acc_max_p2_rel,
    })
}

fn check_c_eot_zero_leak(rt: &Runtime) -> Value {
    println!("\n=== [Check (c)] Cross-EOT (31984) Zero-Leak across GQA + QK-Norm + ValRes + HeadGate + BlockAttnRes ===");
    let cfg = BackboneCfg {
        vocab: 32000,
        d_model: 64,
        layers: 4,
        n_q_heads: 4,
        n_kv_heads: 1, // 4:1 GQA
        ffh: 128,
        seq: 16,
        batch: 1,
        rope_base: ROPE_BASE_DEFAULT,
        eot: Some(EOT),
        qk_norm: true,
        val_res: true,
        gated_attn: true,
        attn_res_blocks: 2,
        ar_sparse: env_or("BB_AR_SPARSE", 0usize) != 0,
        ar_barriers: env_or("BB_AR_BARRIERS", 0usize) != 0,
    };
    let lm = lm_forward(&cfg);
    let g = &lm.graph;
    let w0 = init_weights(&lm.metas, cfg.layers, 42);
    let mut ins = zeros_inputs_f32(g);
    for (i, &p) in lm.params.iter().enumerate() {
        ins[input_index(g, p)] = w0[i].clone();
    }
    for (t, vals) in &lm.consts {
        ins[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let (prog, couts) = compile_prog(rt, g, &[lm.logits, lm.nll, lm.loss], &lm.boundaries, &ins, true, true);
    let tok_id = prog.input(input_index(g, lm.tokens));
    let tgt_id = prog.input(input_index(g, lm.targets));

    // Base: doc1 = pos 0..5, EOT = pos 5 (31984), doc2 = pos 6..16
    let x_base: Vec<f32> = vec![
        10.0, 11.0, 12.0, 13.0, 14.0, EOT as f32,
        20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0,
    ];
    let y_base: Vec<f32> = vec![
        11.0, 12.0, 13.0, 14.0, EOT as f32, 20.0,
        21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0, 30.0,
    ];
    // Perturb POST-EOT (doc2, pos 6..16) -> verify PREFIX (pos 0..=5) has 0.0 diff (strict causality)
    let x_post_pert: Vec<f32> = vec![
        10.0, 11.0, 12.0, 13.0, 14.0, EOT as f32,
        999.0, 888.0, 777.0, 666.0, 555.0, 444.0, 333.0, 222.0, 111.0, 100.0,
    ];
    // Perturb PRE-EOT (doc1, pos 0..5) -> verify DOC2 (pos 6..16) has 0.0 diff (cross-doc EOT isolation)
    let x_pre_pert: Vec<f32> = vec![
        99.0, 88.0, 77.0, 66.0, 55.0, EOT as f32,
        20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0,
    ];
    // Perturb target AT EOT position (pos 5) -> verify loss has 0.0 diff (EOT target masking)
    let mut y_eot_pert = y_base.clone();
    y_eot_pert[5] = 12345.0;

    let run_one = |x: &[f32], y: &[f32]| -> (Vec<f32>, Vec<f32>, f32) {
        prog.write(rt, tok_id, x);
        prog.write(rt, tgt_id, y);
        prog.run(rt);
        (
            prog.read(rt, couts[0]),
            prog.read(rt, couts[1]),
            prog.read(rt, couts[2])[0],
        )
    };

    let (l_base, n_base, loss_base) = run_one(&x_base, &y_base);
    let (l_post, n_post, _) = run_one(&x_post_pert, &y_base);
    let (l_pre, n_pre, _) = run_one(&x_pre_pert, &y_base);
    let (_, _, loss_eot) = run_one(&x_base, &y_eot_pert);

    let max_diff_range = |a: &[f32], b: &[f32], positions: std::ops::Range<usize>, stride: usize| -> f32 {
        let mut mx = 0.0f32;
        for pos in positions {
            for v in 0..stride {
                mx = mx.max((a[pos * stride + v] - b[pos * stride + v]).abs());
            }
        }
        mx
    };

    let prefix_logit_diff = max_diff_range(&l_base, &l_post, 0..6, cfg.vocab);
    let prefix_nll_diff = max_diff_range(&n_base, &n_post, 0..6, 1);
    let doc2_logit_diff = max_diff_range(&l_base, &l_pre, 6..16, cfg.vocab);
    let doc2_nll_diff = max_diff_range(&n_base, &n_pre, 6..16, 1);
    let eot_target_loss_diff = (loss_base - loss_eot).abs();
    // Non-triviality checks
    let post_pert_doc2_diff = max_diff_range(&l_base, &l_post, 6..16, cfg.vocab);
    let pre_pert_doc1_diff = max_diff_range(&l_base, &l_pre, 0..5, cfg.vocab);

    let pass = prefix_logit_diff == 0.0
        && prefix_nll_diff == 0.0
        && doc2_logit_diff == 0.0
        && doc2_nll_diff == 0.0
        && eot_target_loss_diff == 0.0
        && post_pert_doc2_diff > 1e-4
        && pre_pert_doc1_diff > 1e-4;
    println!(
        "  post-EOT pert -> prefix(0..6) logit_diff={prefix_logit_diff} nll_diff={prefix_nll_diff} (doc2_diff={post_pert_doc2_diff:.3e})"
    );
    println!(
        "  pre-EOT  pert -> doc2(6..16)  logit_diff={doc2_logit_diff} nll_diff={doc2_nll_diff} (doc1_diff={pre_pert_doc1_diff:.3e})"
    );
    println!("  EOT target pert -> loss_diff={eot_target_loss_diff}");
    println!("  [Check (c)] PASS = {pass}");
    json!({
        "pass": pass,
        "eot_token": EOT,
        "post_eot_pert_prefix_logit_diff": prefix_logit_diff,
        "post_eot_pert_prefix_nll_diff": prefix_nll_diff,
        "pre_eot_pert_doc2_logit_diff": doc2_logit_diff,
        "pre_eot_pert_doc2_nll_diff": doc2_nll_diff,
        "eot_pos_target_loss_diff": eot_target_loss_diff,
        "nontrivial_doc2_diff": post_pert_doc2_diff,
        "nontrivial_doc1_diff": pre_pert_doc1_diff,
    })
}

fn check_d_step1_zero_update(rt: &Runtime) -> Value {
    println!("\n=== [Check (d)] Step-1 zero_update_count == 0 (VOCAB=32000, B4 full features + NorMuon) ===");
    let cfg = BackboneCfg {
        vocab: 32000,
        d_model: 256,
        layers: 4,
        n_q_heads: 4,
        n_kv_heads: 1, // 4:1 GQA, hd=64
        ffh: 480,
        seq: 64,
        batch: 2,
        rope_base: ROPE_BASE_DEFAULT,
        eot: Some(EOT),
        qk_norm: true,
        val_res: true,
        gated_attn: true,
        attn_res_blocks: 2,
        ar_sparse: env_or("BB_AR_SPARSE", 0usize) != 0,
        ar_barriers: env_or("BB_AR_BARRIERS", 0usize) != 0,
    };
    let micro_g = lm_micro_grad(&cfg);
    let opt_g = lm_opt_step(&micro_g.lm.metas, OptKind::NorMuon, OrthKind::Ps255, 0.9, 0.95, 0.95, 1e-8);
    let w0 = init_weights(&micro_g.lm.metas, cfg.layers, 1);

    let mut min_in = zeros_inputs_f32(&micro_g.lm.graph);
    for (i, &p) in micro_g.lm.params.iter().enumerate() {
        min_in[input_index(&micro_g.lm.graph, p)] = w0[i].clone();
    }
    for (t, vals) in &micro_g.lm.consts {
        min_in[input_index(&micro_g.lm.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let mouts = micro_g.outputs();
    let (mprog, mcouts) = compile_prog(rt, &micro_g.lm.graph, &mouts, &micro_g.lm.boundaries, &min_in, true, true);

    let mut oin = zeros_inputs_f32(&opt_g.graph);
    for (i, s) in opt_g.states.iter().enumerate() {
        oin[input_index(&opt_g.graph, s.p)] = w0[i].clone();
    }
    let oouts = opt_g.outputs();
    let (oprog, ocouts) = compile_prog(rt, &opt_g.graph, &oouts, &opt_g.barriers, &oin, true, false);

    let mut rng = Rng::at(77, 1, 0);
    let mut x: Vec<f32> = (0..cfg.batch * cfg.seq)
        .map(|_| (rng.next() % 31900) as f32)
        .collect();
    x[20] = EOT as f32;
    let y: Vec<f32> = (0..cfg.batch * cfg.seq)
        .map(|_| (rng.next() % 31900) as f32)
        .collect();

    mprog.write(rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.lm.tokens)), &x);
    mprog.write(rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.lm.targets)), &y);
    mprog.write(rt, mprog.input(input_index(&micro_g.lm.graph, micro_g.hyper)), &[0.0, 1.0]);
    mprog.run(rt);
    let loss = mprog.read(rt, mcouts[0])[0];
    for (i, &og) in opt_g.grads.iter().enumerate() {
        oprog.copy(rt, oprog.input(input_index(&opt_g.graph, og)), &mprog, mcouts[1 + i]);
    }
    let hyp = [0.1f32, 0.05f32, 6e-3f32, 1.0f32, 0.1f32, 2e-3f32];
    oprog.write(rt, oprog.input(input_index(&opt_g.graph, opt_g.hyper)), &hyp);
    let t_opt = Instant::now();
    oprog.run(rt);
    rt.sync();
    let opt_ms = t_opt.elapsed().as_secs_f64() * 1e3;

    let grad_sq = oprog.read(rt, ocouts[0])[0];
    let clip_scale = oprog.read(rt, ocouts[1])[0];
    let update_sq = oprog.read(rt, ocouts[2])[0];
    let param_sq = oprog.read(rt, ocouts[3])[0];
    let w1: Vec<Vec<f32>> = (0..micro_g.lm.metas.len())
        .map(|i| oprog.read(rt, ocouts[LmOptStep::N_DIAG + i]))
        .collect();

    let vram_mib = query_self_vram_mib();
    let diag = log_tensor_diag(1, &micro_g.lm.metas, &w0, &w1, cfg.vocab, cfg.d_model, None);
    let zero_cnt = diag["zero_update_count"].as_u64().unwrap();
    let all_finite = loss.is_finite()
        && grad_sq.is_finite()
        && update_sq.is_finite()
        && w1.iter().all(|t| t.iter().all(|v| v.is_finite()));
    let vram_ok = vram_mib.map_or(true, |m| m <= 1126); // <= 1.1 GB = 1126 MiB
    let pass = zero_cnt == 0 && all_finite && vram_ok;

    println!(
        "  step1: loss={loss:.4} grad_norm={:.4} clip={clip_scale:.4} upd_norm={:.4} param_norm={:.4} opt_ms={opt_ms:.2} vram_mib={vram_mib:?}",
        (grad_sq as f64).sqrt(),
        (update_sq as f64).sqrt(),
        (param_sq as f64).sqrt()
    );
    println!(
        "  tensors={} zero_update_count={zero_cnt} min_ratio={:.3e} max_ratio={:.3e} emb_row_norm=[{:.4}, {:.4}]",
        diag["n_tensors"],
        diag["min_ratio"].as_f64().unwrap_or(0.0),
        diag["max_ratio"].as_f64().unwrap_or(0.0),
        diag["emb_row_norm_min"].as_f64().unwrap_or(0.0),
        diag["emb_row_norm_max"].as_f64().unwrap_or(0.0),
    );
    println!("  [Check (d)] PASS = {pass}");

    json!({
        "pass": pass,
        "loss": loss,
        "grad_norm": (grad_sq as f64).sqrt(),
        "clip_scale": clip_scale,
        "update_norm": (update_sq as f64).sqrt(),
        "param_norm": (param_sq as f64).sqrt(),
        "opt_ms": opt_ms,
        "self_vram_mib": vram_mib,
        "all_finite": all_finite,
        "n_tensors": diag["n_tensors"],
        "zero_update_count": zero_cnt,
        "zero_updates": diag["zero_updates"],
        "min_ratio": diag["min_ratio"],
        "max_ratio": diag["max_ratio"],
        "emb_row_norm_min": diag["emb_row_norm_min"],
        "emb_row_norm_max": diag["emb_row_norm_max"],
    })
}

fn run_selftest(out_path: &str) {
    let rt = Runtime::cuda().expect("CUDA runtime required");
    println!("=== backbone_bench Phase 1 selftest (backend: {:?} — {}) ===", rt.kind(), rt.name());
    let a = check_a_normuon_orth(&rt);
    let b = check_b_parity_and_grads(&rt);
    let c = check_c_eot_zero_leak(&rt);
    let d = check_d_step1_zero_update(&rt);
    let peak_vram_mib = query_self_vram_mib();
    let all_pass = a["pass"].as_bool().unwrap()
        && b["pass"].as_bool().unwrap()
        && c["pass"].as_bool().unwrap()
        && d["pass"].as_bool().unwrap();
    let report = json!({
        "all_pass": all_pass,
        "peak_self_vram_mib": peak_vram_mib,
        "check_a_normuon_orth": a,
        "check_b_f64_cuda_parity": b,
        "check_c_eot_zero_leak": c,
        "check_d_step1_zero_update": d,
    });
    write_atomic(out_path, &serde_json::to_vec_pretty(&report).unwrap());
    println!("\n=== SELFTEST ALL_PASS = {all_pass} (vram_mib={peak_vram_mib:?}) -> {out_path} ===");
    assert!(all_pass, "Phase 1 selftest failed — see {out_path}");
}

// ─── Training Engine (Single + Accum / Split Opt) ───────────────────────────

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
    Split {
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
            Self::Split { opt, p_ids, .. } => p_ids.iter().map(|&id| opt.read(rt, id)).collect(),
        }
    }
    fn read_all_state(&self, rt: &Runtime) -> Vec<Vec<f32>> {
        let (prog, p_ids, m_ids, v_ids) = match self {
            Self::Single { prog, p_ids, m_ids, v_ids, .. } => (prog, p_ids, m_ids, v_ids),
            Self::Split { opt, p_ids, m_ids, v_ids, .. } => (opt, p_ids, m_ids, v_ids),
        };
        let mut tensors: Vec<Vec<f32>> = p_ids.iter().map(|&t| prog.read(rt, t)).collect();
        tensors.extend(m_ids.iter().map(|&t| prog.read(rt, t)));
        tensors.extend(v_ids.iter().map(|&t| prog.read(rt, t)));
        tensors
    }
    fn copy_weights_to(&self, rt: &Runtime, dst: &Program, dst_g: &TensorGraph, dst_params: &[TensorId]) {
        let (src, p_ids) = match self {
            Self::Single { prog, p_ids, .. } => (prog, p_ids),
            Self::Split { opt, p_ids, .. } => (opt, p_ids),
        };
        for (i, &p) in dst_params.iter().enumerate() {
            dst.copy(rt, dst.input(input_index(dst_g, p)), src, p_ids[i]);
        }
    }
}

struct BuiltTrainer {
    engine: TrainEngine,
    metas: Vec<ParamMeta>,
    p_sizes: Vec<usize>,
    m_sizes: Vec<usize>,
    v_sizes: Vec<usize>,
    n_params: usize,
    start: usize,
}

fn load_or_init_state(
    cfg: &RunCfg,
    metas: &[ParamMeta],
    p_sizes: &[usize],
    m_sizes: &[usize],
    v_sizes: &[usize],
    n_params: usize,
    resume_path: Option<&str>,
) -> (usize, Vec<Vec<f32>>, Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)>) {
    if let Some(path) = resume_path {
        let all: Vec<usize> = p_sizes
            .iter()
            .chain(m_sizes)
            .chain(v_sizes)
            .copied()
            .collect();
        let (h, mut t) = read_ckpt(path, &all);
        assert_eq!(
            h["n_params"].as_u64(),
            Some(n_params as u64),
            "checkpoint of another model"
        );
        let n = p_sizes.len();
        let v = t.split_off(2 * n);
        let m = t.split_off(n);
        let step = h["step"].as_u64().unwrap() as usize;
        println!("resumed {path} at step {step}");
        (step, t, Some((m, v)))
    } else {
        (0, init_weights(metas, cfg.layers, cfg.seed), None)
    }
}

fn build_trainer(rt: &Runtime, cfg: &RunCfg, resume_path: Option<&str>) -> BuiltTrainer {
    let bcfg = cfg.backbone(cfg.batch);
    let inp = |p: &Program, gr: &TensorGraph, t: TensorId| p.input(input_index(gr, t));
    // Use Single fused program only for AdamW + grad_accum == 1;
    // use Split (micro_grad [native=true] + opt_step [native=opt_native]) for NorMuon OR grad_accum > 1.
    let use_single = cfg.opt == OptKind::AdamW && cfg.grad_accum == 1;

    if use_single {
        let step_g = lm_train_step(
            &bcfg,
            cfg.opt,
            cfg.orth,
            cfg.beta1,
            cfg.beta2,
            cfg.muon_mu,
            1e-8,
        );
        let lm = &step_g.lm;
        let g = &lm.graph;
        let metas = lm.metas.clone();
        let p_sizes: Vec<usize> = metas.iter().map(|m| m.shape.iter().product()).collect();
        let m_sizes = p_sizes.clone();
        let v_sizes = p_sizes.clone();
        let n_params: usize = p_sizes.iter().sum();
        let (start, weights, moments) =
            load_or_init_state(cfg, &metas, &p_sizes, &m_sizes, &v_sizes, n_params, resume_path);

        let mut inputs = zeros_inputs_f32(g);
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
        let (prog, couts) = compile_prog(rt, g, &outs, &lm.boundaries, &inputs, true, cfg.use_stabilize);
        drop(inputs);

        let tok = inp(&prog, g, lm.tokens);
        let tgt = inp(&prog, g, lm.targets);
        let hyper = inp(&prog, g, step_g.hyper);
        let n = step_g.states.len();
        let nd = LmTrainStep::N_DIAG;
        let swaps: Vec<(TensorId, TensorId)> = step_g
            .states
            .iter()
            .enumerate()
            .flat_map(|(i, s)| {
                [
                    (s.p, couts[nd + i]),
                    (s.m, couts[nd + n + i]),
                    (s.v, couts[nd + 2 * n + i]),
                ]
            })
            .map(|(src, new)| (inp(&prog, g, src), new))
            .collect();
        let p_ids: Vec<TensorId> = step_g.states.iter().map(|s| inp(&prog, g, s.p)).collect();
        let m_ids: Vec<TensorId> = step_g.states.iter().map(|s| inp(&prog, g, s.m)).collect();
        let v_ids: Vec<TensorId> = step_g.states.iter().map(|s| inp(&prog, g, s.v)).collect();

        BuiltTrainer {
            engine: TrainEngine::Single {
                prog,
                couts,
                tok,
                tgt,
                hyper,
                swaps,
                p_ids,
                m_ids,
                v_ids,
            },
            metas,
            p_sizes,
            m_sizes,
            v_sizes,
            n_params,
            start,
        }
    } else {
        let micro_g: LmMicroGrad = lm_micro_grad(&bcfg);
        let lm = &micro_g.lm;
        let g = &lm.graph;
        let metas = lm.metas.clone();
        let opt_g: LmOptStep = lm_opt_step(
            &metas,
            cfg.opt,
            cfg.orth,
            cfg.beta1,
            cfg.beta2,
            cfg.muon_mu,
            1e-8,
        );
        let p_sizes: Vec<usize> = metas.iter().map(|m| m.shape.iter().product()).collect();
        let m_sizes: Vec<usize> = opt_g.m_shapes.iter().map(|s| s.iter().product()).collect();
        let v_sizes: Vec<usize> = opt_g.v_shapes.iter().map(|s| s.iter().product()).collect();
        let n_params: usize = p_sizes.iter().sum();
        let (start, weights, moments) =
            load_or_init_state(cfg, &metas, &p_sizes, &m_sizes, &v_sizes, n_params, resume_path);

        let mut min_in = zeros_inputs_f32(g);
        for (i, &p) in lm.params.iter().enumerate() {
            min_in[input_index(g, p)] = weights[i].clone();
        }
        for (t, vals) in &lm.consts {
            min_in[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
        }
        let mouts = micro_g.outputs();
        let (micro, m_couts) = compile_prog(rt, g, &mouts, &lm.boundaries, &min_in, true, cfg.use_stabilize);
        drop(min_in);

        let og = &opt_g.graph;
        let mut oin = zeros_inputs_f32(og);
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
        let (opt, o_couts) = compile_prog(rt, og, &oouts, &opt_g.barriers, &oin, cfg.opt_native, false);
        drop(oin);

        let m_tok = inp(&micro, g, lm.tokens);
        let m_tgt = inp(&micro, g, lm.targets);
        let m_hyper = inp(&micro, g, micro_g.hyper);
        let m_p_ids: Vec<TensorId> = lm.params.iter().map(|&p| inp(&micro, g, p)).collect();
        let m_acc_ids: Vec<TensorId> = micro_g.acc_in.iter().map(|&a| inp(&micro, g, a)).collect();
        let m_acc_swaps: Vec<(TensorId, TensorId)> = m_acc_ids
            .iter()
            .enumerate()
            .map(|(i, &a)| (a, m_couts[1 + i]))
            .collect();

        let o_hyper = inp(&opt, og, opt_g.hyper);
        let o_g_ids: Vec<TensorId> = opt_g.grads.iter().map(|&gr| inp(&opt, og, gr)).collect();
        let n = opt_g.states.len();
        let nd = LmOptStep::N_DIAG;
        let o_swaps: Vec<(TensorId, TensorId)> = opt_g
            .states
            .iter()
            .enumerate()
            .flat_map(|(i, s)| {
                [
                    (s.p, o_couts[nd + i]),
                    (s.m, o_couts[nd + n + i]),
                    (s.v, o_couts[nd + 2 * n + i]),
                ]
            })
            .map(|(src, new)| (inp(&opt, og, src), new))
            .collect();
        let p_ids: Vec<TensorId> = opt_g.states.iter().map(|s| inp(&opt, og, s.p)).collect();
        let m_ids: Vec<TensorId> = opt_g.states.iter().map(|s| inp(&opt, og, s.m)).collect();
        let v_ids: Vec<TensorId> = opt_g.states.iter().map(|s| inp(&opt, og, s.v)).collect();

        BuiltTrainer {
            engine: TrainEngine::Split {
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
            metas,
            p_sizes,
            m_sizes,
            v_sizes,
            n_params,
            start,
        }
    }
}

// ─── Trainer (`train`) ──────────────────────────────────────────────────────

fn run_train() {
    let wall_t0 = Instant::now();
    let cfg = RunCfg::from_env();
    std::fs::create_dir_all(&cfg.out).unwrap();
    let data_dir = env_str("BB_DATA", "/mnt/data/scratch/text/lm/tokens/tok32k_v1");
    let skip: Vec<String> = env_str("BB_SKIP_SRC", "osbooks-nc")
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
        "train {} tokens ({train_n_wins} valid windows) in {} shards; val {} tokens ({val_n_wins} valid windows)",
        train.total(),
        train.names.len(),
        val.total()
    );

    let rt = Runtime::cuda().expect("CUDA runtime required");
    let t0 = Instant::now();
    let resume_path = std::env::var("BB_RESUME").ok();
    let mut tr_built = build_trainer(&rt, &cfg, resume_path.as_deref());
    println!(
        "arm={} params={} ({:.4}M) opt={:?} orth={:?} sched={} lr={} adam_lr={} accum={} (eff_batch={})",
        cfg.arm,
        tr_built.n_params,
        tr_built.n_params as f64 / 1e6,
        cfg.opt,
        cfg.orth,
        cfg.sched,
        cfg.lr,
        cfg.adam_lr,
        cfg.grad_accum,
        cfg.batch * cfg.grad_accum,
    );

    // Validation forward program
    let eb = cfg.batch.min(8);
    let ev = lm_forward(&cfg.backbone(eb));
    let mut ev_in = zeros_inputs_f32(&ev.graph);
    for (t, vals) in &ev.consts {
        ev_in[input_index(&ev.graph, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let (ev_prog, ev_outs) = compile_prog(&rt, &ev.graph, &[ev.loss], &ev.boundaries, &ev_in, true, cfg.use_stabilize);
    drop(ev_in);
    let compile_s = t0.elapsed().as_secs_f64();
    println!("compiled in {compile_s:.1}s");

    let make_val_windows = |target_tokens: usize| -> Vec<Vec<u16>> {
        let batches = (target_tokens + eb * cfg.seq - 1) / (eb * cfg.seq);
        let n_val = batches * eb;
        (0..n_val)
            .map(|i| val.window_uniform(&val_vc, val_n_wins * i as u64 / n_val as u64, cfg.seq + 1))
            .collect()
    };
    let val_mid_windows = make_val_windows(cfg.eval_tokens);
    let val_final_windows = if cfg.eval_final_tokens == cfg.eval_tokens {
        val_mid_windows.clone()
    } else {
        make_val_windows(cfg.eval_final_tokens)
    };

    let log_path = format!("{}/log.jsonl", cfg.out);
    let evlog_path = format!("{}/eval.jsonl", cfg.out);
    let diag_path = format!("{}/tensor_diag.jsonl", cfg.out);
    if tr_built.start > 0 {
        for p in [&log_path, &evlog_path, &diag_path] {
            truncate_jsonl(p, tr_built.start);
        }
    }
    let open = |p: &str| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .unwrap()
    };
    let mut log = open(&log_path);
    let mut evlog = open(&evlog_path);
    let mut diag_log = open(&diag_path);
    write_atomic(
        &format!("{}/config.json", cfg.out),
        &serde_json::to_vec_pretty(&cfg.json()).unwrap(),
    );
    let stop_at: usize = env_or("BB_STOP_AT", usize::MAX);

    let evaluate = |engine: &TrainEngine,
                    s: usize,
                    windows: &[Vec<u16>],
                    tag: &str,
                    evlog: &mut std::fs::File|
     -> (f64, f64) {
        engine.copy_weights_to(&rt, &ev_prog, &ev.graph, &ev.params);
        let ev_tok = ev_prog.input(input_index(&ev.graph, ev.tokens));
        let ev_tgt = ev_prog.input(input_index(&ev.graph, ev.targets));
        let n_batches = windows.len() / eb;
        let mut tot = 0.0f64;
        for bi in 0..n_batches {
            let (mut x, mut y) = (Vec::with_capacity(eb * cfg.seq), Vec::with_capacity(eb * cfg.seq));
            for w in &windows[bi * eb..(bi + 1) * eb] {
                x.extend(w[..cfg.seq].iter().map(|&t| t as f32));
                y.extend(w[1..].iter().map(|&t| t as f32));
            }
            ev_prog.write(&rt, ev_tok, &x);
            ev_prog.write(&rt, ev_tgt, &y);
            ev_prog.run(&rt);
            tot += ev_prog.read(&rt, ev_outs[0])[0] as f64;
        }
        let nats = tot / n_batches as f64;
        let bpc = nats_to_bpc(nats);
        let line = json!({
            "step": s,
            "tag": tag,
            "val_nats": nats,
            "val_bpc": bpc,
            "val_ppl": nats.exp(),
            "windows": windows.len(),
            "eval_tokens": windows.len() * cfg.seq,
            "seq": cfg.seq,
        });
        writeln!(evlog, "{line}").unwrap();
        evlog.flush().unwrap();
        println!("eval {line}");
        (nats, bpc)
    };

    let save = |engine: &TrainEngine, s: usize, last_eval: f64| {
        let tensors = engine.read_all_state(&rt);
        let header = json!({
            "step": s,
            "n_params": tr_built.n_params,
            "cfg": cfg.json(),
            "p_sizes": tr_built.p_sizes,
            "m_sizes": tr_built.m_sizes,
            "v_sizes": tr_built.v_sizes,
            "last_val_nats": last_eval,
        });
        let path = format!("{}/ckpt_{s:07}.bin", cfg.out);
        write_ckpt(&path, &header, &tensors);
        println!("saved {path}");
    };

    let (mut x, mut y) = (vec![0f32; cfg.batch * cfg.seq], vec![0f32; cfg.batch * cfg.seq]);
    let mut last_eval_nats = f64::NAN;
    let mut last_eval_bpc = f64::NAN;
    let mut peak_vram_mib: u64 = query_self_vram_mib().unwrap_or(0);
    let mut opt_ms_sum = 0.0f64;
    let mut opt_ms_cnt = 0usize;
    let tokens_per_step = cfg.batch * cfg.grad_accum * cfg.seq;
    let mut step_time_sum = 0.0f64;
    let mut step_time_cnt = 0usize;
    let mut done = tr_built.start;
    let mut stop_reason = "completed";

    for s in tr_built.start..cfg.steps {
        let step_num = s + 1;
        let want_diag = step_num == 1
            || (cfg.tensor_diag_every > 0 && step_num % cfg.tensor_diag_every == 0)
            || step_num == cfg.steps;
        let w_before = want_diag.then(|| tr_built.engine.read_weights(&rt));

        let mut rng = Rng::at(cfg.seed, 1, s as u64);
        let (lr, adam_lr) = cfg.lr_at(s);
        let t = step_num as i32;
        let hyp = [
            (1.0 - cfg.beta1.powi(t)) as f32,
            (1.0 - cfg.beta2.powi(t)) as f32,
            lr as f32,
            cfg.clip as f32,
            cfg.wd as f32,
            adam_lr as f32,
        ];

        let ts = Instant::now();
        let (d, opt_ms): ([f32; 5], f64) = match &mut tr_built.engine {
            TrainEngine::Single {
                prog,
                couts,
                tok,
                tgt,
                hyper,
                swaps,
                ..
            } => {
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
                assert!(
                    d.iter().all(|v| v.is_finite()),
                    "non-finite step {step_num} BEFORE swap: {d:?}"
                );
                for &(old, new) in swaps.iter() {
                    prog.swap(old, new);
                }
                (d, 0.0)
            }
            TrainEngine::Split {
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
                    assert!(ml.is_finite(), "non-finite micro loss at step {step_num} m={m}: {ml}");
                    loss_acc += ml as f64 * inv_k as f64;
                    for &(old, new) in m_acc_swaps.iter() {
                        micro.swap(old, new);
                    }
                }
                for i in 0..o_g_ids.len() {
                    opt.copy(&rt, o_g_ids[i], micro, m_acc_ids[i]);
                }
                opt.write(&rt, *o_hyper, &hyp);
                let t_opt = Instant::now();
                opt.run(&rt);
                let d = [
                    loss_acc as f32,
                    opt.read(&rt, o_couts[0])[0],
                    opt.read(&rt, o_couts[1])[0],
                    opt.read(&rt, o_couts[2])[0],
                    opt.read(&rt, o_couts[3])[0],
                ];
                let opt_ms = t_opt.elapsed().as_secs_f64() * 1e3;
                assert!(
                    d.iter().all(|v| v.is_finite()),
                    "non-finite step {step_num} BEFORE swap: {d:?}"
                );
                for &(old, new) in o_swaps.iter() {
                    opt.swap(old, new);
                }
                for i in 0..m_p_ids.len() {
                    micro.copy(&rt, m_p_ids[i], opt, p_ids[i]);
                }
                (d, opt_ms)
            }
        };
        let dt = ts.elapsed().as_secs_f64();
        // Exclude step 1 (JIT warmup) from steady-state tok/s and opt_ms averages
        if step_num > tr_built.start + 1 {
            step_time_sum += dt;
            step_time_cnt += 1;
            if opt_ms > 0.0 {
                opt_ms_sum += opt_ms;
                opt_ms_cnt += 1;
            }
        }
        if step_num == tr_built.start + 2 || step_num == cfg.steps {
            if let Some(m) = query_self_vram_mib() {
                peak_vram_mib = peak_vram_mib.max(m);
            }
        }

        let line = json!({
            "step": step_num,
            "lr": lr,
            "adam_lr": adam_lr,
            "loss": d[0],
            "grad_norm": (d[1] as f64).sqrt(),
            "clip_scale": d[2],
            "update_norm": (d[3] as f64).sqrt(),
            "param_norm": (d[4] as f64).sqrt(),
            "step_s": dt,
            "opt_ms": opt_ms,
            "tok_s": tokens_per_step as f64 / dt,
        });
        writeln!(log, "{line}").unwrap();
        if step_num % 100 == 0 || s == tr_built.start || step_num == cfg.steps {
            println!("{line}");
        }
        if let Some(wb) = w_before {
            let wa = tr_built.engine.read_weights(&rt);
            let rec = log_tensor_diag(
                step_num,
                &tr_built.metas,
                &wb,
                &wa,
                cfg.vocab,
                cfg.d,
                Some(&mut diag_log),
            );
            println!(
                "tensor_diag step={step_num} zero_updates={} min_ratio={:.2e} max_ratio={:.2e} emb=[{:.4},{:.4}]",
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
                    "step-1 zero_update_count != 0: {}",
                    rec["zero_updates"]
                );
            }
        }

        done = step_num;
        if done == cfg.steps {
            let (n, b) = evaluate(&tr_built.engine, done, &val_final_windows, "final_2m", &mut evlog);
            last_eval_nats = n;
            last_eval_bpc = b;
        } else if cfg.eval_every > 0 && done % cfg.eval_every == 0 {
            let (n, b) = evaluate(&tr_built.engine, done, &val_mid_windows, "mid", &mut evlog);
            last_eval_nats = n;
            last_eval_bpc = b;
        }
        let saved_here = cfg.ckpt_every > 0 && (done % cfg.ckpt_every == 0 || done == cfg.steps);
        if saved_here {
            save(&tr_built.engine, done, last_eval_nats);
        }
        if done >= stop_at {
            if !saved_here {
                save(&tr_built.engine, done, last_eval_nats);
            }
            stop_reason = "stop_at";
            break;
        }
        if cfg.wall_mins > 0.0 && wall_t0.elapsed().as_secs_f64() >= cfg.wall_mins * 60.0 {
            if !saved_here {
                save(&tr_built.engine, done, last_eval_nats);
            }
            stop_reason = "wall_clock";
            break;
        }
    }
    log.flush().unwrap();
    if let Some(m) = query_self_vram_mib() {
        peak_vram_mib = peak_vram_mib.max(m);
    }
    let steady_tok_s = if step_time_cnt > 0 {
        (step_time_cnt * tokens_per_step) as f64 / step_time_sum
    } else {
        0.0
    };
    let mean_opt_ms = if opt_ms_cnt > 0 {
        opt_ms_sum / opt_ms_cnt as f64
    } else {
        0.0
    };
    let summary = json!({
        "arm": cfg.arm,
        "run": cfg.run,
        "seed": cfg.seed,
        "start": tr_built.start,
        "end": done,
        "stop_reason": stop_reason,
        "compile_s": compile_s,
        "wall_s": wall_t0.elapsed().as_secs_f64(),
        "steady_tok_per_s": steady_tok_s,
        "mean_opt_ms": mean_opt_ms,
        "peak_vram_mib": peak_vram_mib,
        "last_val_nats": last_eval_nats,
        "last_val_bpc": last_eval_bpc,
        "n_params": tr_built.n_params,
        "train_tokens_seen": done * tokens_per_step,
        "cfg": cfg.json(),
    });
    write_atomic(
        &format!("{}/summary_{}_{}.json", cfg.out, tr_built.start, done),
        &serde_json::to_vec_pretty(&summary).unwrap(),
    );
    println!("SUMMARY {summary}");
}

// ─── Phase 2B: Exact P_125M Probe (`probe125m`) ─────────────────────────────

fn run_probe_125m(out_path: &str) {
    let mut cfg = RunCfg::from_env();
    // Ensure P_125M defaults unless explicitly overridden
    if std::env::var("BB_ARM").is_err() {
        cfg.arm = "P_125M".into();
        cfg.layers = env_or("BB_LAYERS", 20);
        cfg.d = env_or("BB_DIM", 768);
        cfg.n_q_heads = env_or("BB_Q_HEADS", 12);
        cfg.n_kv_heads = env_or("BB_KV_HEADS", 3);
        cfg.ffh = env_or("BB_FFH", 1536);
        cfg.qk_norm = env_or("BB_QK_NORM", 1usize) != 0;
        cfg.val_res = env_or("BB_VAL_RES", 1usize) != 0;
        cfg.gated_attn = env_or("BB_GATED_ATTN", 1usize) != 0;
        cfg.attn_res_blocks = env_or("BB_ATTN_RES_BLOCKS", 0usize);
        cfg.seq = env_or("BB_SEQ", 1024);
        cfg.batch = env_or("BB_BATCH", 4);
        cfg.grad_accum = env_or("BB_ACCUM", 16);
        cfg.opt = OptKind::NorMuon;
        cfg.sched = "wsd".into();
    }
    let data_dir = env_str("BB_DATA", "/mnt/data/scratch/text/lm/tokens/tok32k_v1");
    let skip: Vec<String> = env_str("BB_SKIP_SRC", "osbooks-nc")
        .split(',')
        .map(String::from)
        .collect();
    let train = Shards::open(&format!("{data_dir}/train"), &skip);
    let train_vc = train.valid_cum(cfg.seq + 1);
    let train_n_wins = *train_vc.last().unwrap();

    let rt = Runtime::cuda().expect("CUDA runtime required");
    let t_compile = Instant::now();
    let mut built = build_trainer(&rt, &cfg, None);
    let compile_s = t_compile.elapsed().as_secs_f64();
    println!(
        "=== P_125M probe: params={} ({:.4}M) L={} d={} {}Q/{}KV ff={} ar={} seq={} batch={} accum={} compile={compile_s:.1}s ===",
        built.n_params,
        built.n_params as f64 / 1e6,
        cfg.layers,
        cfg.d,
        cfg.n_q_heads,
        cfg.n_kv_heads,
        cfg.ffh,
        cfg.attn_res_blocks,
        cfg.seq,
        cfg.batch,
        cfg.grad_accum,
    );

    let (mut x, mut y) = (vec![0f32; cfg.batch * cfg.seq], vec![0f32; cfg.batch * cfg.seq]);
    let mut rng = Rng::at(cfg.seed, 1, 0);
    let mut micro_ms = Vec::new();
    let mut opt_ms_list = Vec::new();
    let mut peak_vram_mib = query_self_vram_mib().unwrap_or(0);
    let total_micros = cfg.grad_accum + 4; // 1 full LM_ACCUM=16 step + 4 extra micro-steps = 20

    let TrainEngine::Split {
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
    } = &mut built.engine
    else {
        panic!("P_125M probe expects Split engine");
    };

    let inv_k = 1.0f32 / cfg.grad_accum as f32;
    let hyp = [0.1f32, 0.05f32, cfg.lr as f32, cfg.clip as f32, cfg.wd as f32, cfg.adam_lr as f32];
    let mut losses = Vec::new();
    let mut diag_step1 = Value::Null;

    for m_idx in 0..total_micros {
        for b in 0..cfg.batch {
            let w = train.window_uniform(&train_vc, rng.next() % train_n_wins, cfg.seq + 1);
            for i in 0..cfg.seq {
                x[b * cfg.seq + i] = w[i] as f32;
                y[b * cfg.seq + i] = w[i + 1] as f32;
            }
        }
        let is_first_in_step = m_idx % cfg.grad_accum == 0;
        let t_m = Instant::now();
        micro.write(&rt, *m_tok, &x);
        micro.write(&rt, *m_tgt, &y);
        micro.write(&rt, *m_hyper, &[if is_first_in_step { 0.0 } else { 1.0 }, inv_k]);
        micro.run(&rt);
        let ml = micro.read(&rt, m_couts[0])[0];
        let dt_ms = t_m.elapsed().as_secs_f64() * 1e3;
        assert!(ml.is_finite(), "non-finite micro loss at m={m_idx}: {ml}");
        for &(old, new) in m_acc_swaps.iter() {
            micro.swap(old, new);
        }
        micro_ms.push(dt_ms);
        losses.push(ml);
        if let Some(v) = query_self_vram_mib() {
            peak_vram_mib = peak_vram_mib.max(v);
        }
        println!("  micro {:2}/{total_micros}: loss={ml:.4} ms={dt_ms:.1} tok/s={:.0}", m_idx + 1, (cfg.batch * cfg.seq) as f64 / (dt_ms * 1e-3));

        if m_idx + 1 == cfg.grad_accum {
            for i in 0..o_g_ids.len() {
                opt.copy(&rt, o_g_ids[i], micro, m_acc_ids[i]);
            }
            opt.write(&rt, *o_hyper, &hyp);
            let t_o = Instant::now();
            opt.run(&rt);
            let grad_sq = opt.read(&rt, o_couts[0])[0];
            let clip_scale = opt.read(&rt, o_couts[1])[0];
            let update_sq = opt.read(&rt, o_couts[2])[0];
            let param_sq = opt.read(&rt, o_couts[3])[0];
            let o_ms = t_o.elapsed().as_secs_f64() * 1e3;
            assert!(grad_sq.is_finite() && update_sq.is_finite(), "non-finite opt step");
            opt_ms_list.push(o_ms);
            for &(old, new) in o_swaps.iter() {
                opt.swap(old, new);
            }
            for i in 0..m_p_ids.len() {
                micro.copy(&rt, m_p_ids[i], opt, p_ids[i]);
            }
            if let Some(v) = query_self_vram_mib() {
                peak_vram_mib = peak_vram_mib.max(v);
            }
            diag_step1 = json!({
                "grad_norm": (grad_sq as f64).sqrt(),
                "clip_scale": clip_scale,
                "update_norm": (update_sq as f64).sqrt(),
                "param_norm": (param_sq as f64).sqrt(),
                "opt_ms": o_ms,
            });
            println!("  opt_step (NorMuon+AdamW): {diag_step1}");
        }
    }

    // Steady-state micro-step timing (skip micro 0 warmup)
    let steady_micros = &micro_ms[1..];
    let mean_micro_ms = steady_micros.iter().sum::<f64>() / steady_micros.len() as f64;
    let opt_ms = opt_ms_list[0];
    let full_step_s = (mean_micro_ms * cfg.grad_accum as f64 + opt_ms) * 1e-3;
    let full_step_tok_s = (cfg.batch * cfg.grad_accum * cfg.seq) as f64 / full_step_s;
    let micro_only_tok_s = (cfg.batch * cfg.seq) as f64 / (mean_micro_ms * 1e-3);
    let opt_overhead_pct = 100.0 * opt_ms / (mean_micro_ms * cfg.grad_accum as f64 + opt_ms);

    let report = json!({
        "n_params": built.n_params,
        "cfg": cfg.json(),
        "compile_s": compile_s,
        "total_micros": total_micros,
        "micro_ms": micro_ms,
        "steady_mean_micro_ms": mean_micro_ms,
        "normuon_opt_ms": opt_ms,
        "opt_overhead_pct": opt_overhead_pct,
        "micro_only_tok_per_s": micro_only_tok_s,
        "full_step_s": full_step_s,
        "full_step_tok_per_s": full_step_tok_s,
        "peak_vram_mib": peak_vram_mib,
        "step1_diag": diag_step1,
    });
    write_atomic(out_path, &serde_json::to_vec_pretty(&report).unwrap());
    println!("\n=== P_125M PROBE DONE -> {out_path} ===");
    println!(
        "  full_step_tok/s={full_step_tok_s:.1}  micro_ms={mean_micro_ms:.1}  opt_ms={opt_ms:.1} ({opt_overhead_pct:.2}%)  peak_vram_mib={peak_vram_mib}"
    );
}

// ─── Phase 2B: Bit-Exact Resume Check (`resumetest`) ────────────────────────

fn run_resume_test(out_path: &str) {
    assert_eq!(
        std::env::var("TANG_NO_INDEX_ADD").as_deref(),
        Ok("1"),
        "resumetest requires TANG_NO_INDEX_ADD=1 for bit-exact determinism"
    );
    let mut cfg = RunCfg::from_env();
    cfg.steps = 20;
    cfg.eval_every = 0;
    cfg.ckpt_every = 0;
    cfg.tensor_diag_every = 0;
    let base_dir = format!("{}_resumetest_tmp", cfg.out);
    let _ = std::fs::remove_dir_all(&base_dir);
    std::fs::create_dir_all(&base_dir).unwrap();

    let data_dir = env_str("BB_DATA", "/mnt/data/scratch/text/lm/tokens/tok32k_v1");
    let skip: Vec<String> = env_str("BB_SKIP_SRC", "osbooks-nc")
        .split(',')
        .map(String::from)
        .collect();
    let train = Shards::open(&format!("{data_dir}/train"), &skip);
    let train_vc = train.valid_cum(cfg.seq + 1);
    let train_n_wins = *train_vc.last().unwrap();
    let rt = Runtime::cuda().expect("CUDA runtime required");

    let run_segment = |start_ckpt: Option<&str>, end_step: usize, save_path: &str| -> Vec<[f32; 5]> {
        let mut built = build_trainer(&rt, &cfg, start_ckpt);
        let (mut x, mut y) = (vec![0f32; cfg.batch * cfg.seq], vec![0f32; cfg.batch * cfg.seq]);
        let mut out_scalars = Vec::new();
        for s in built.start..end_step {
            let step_num = s + 1;
            let mut rng = Rng::at(cfg.seed, 1, s as u64);
            let (lr, adam_lr) = cfg.lr_at(s);
            let t = step_num as i32;
            let hyp = [
                (1.0 - cfg.beta1.powi(t)) as f32,
                (1.0 - cfg.beta2.powi(t)) as f32,
                lr as f32,
                cfg.clip as f32,
                cfg.wd as f32,
                adam_lr as f32,
            ];
            let d: [f32; 5] = match &mut built.engine {
                TrainEngine::Split {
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
                    for &(old, new) in o_swaps.iter() {
                        opt.swap(old, new);
                    }
                    for i in 0..m_p_ids.len() {
                        micro.copy(&rt, m_p_ids[i], opt, p_ids[i]);
                    }
                    d
                }
                TrainEngine::Single {
                    prog,
                    couts,
                    tok,
                    tgt,
                    hyper,
                    swaps,
                    ..
                } => {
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
                    for &(old, new) in swaps.iter() {
                        prog.swap(old, new);
                    }
                    d
                }
            };
            out_scalars.push(d);
        }
        let tensors = built.engine.read_all_state(&rt);
        let header = json!({
            "step": end_step,
            "n_params": built.n_params,
            "cfg": cfg.json(),
        });
        write_ckpt(save_path, &header, &tensors);
        out_scalars
    };

    let straight_ckpt = format!("{base_dir}/straight_20.bin");
    let mid_ckpt = format!("{base_dir}/split_10.bin");
    let split_ckpt = format!("{base_dir}/split_20.bin");

    println!("=== Bit-exact resume test: 20 straight vs 10 + stop + resume + 10 ===");
    let s_all = run_segment(None, 20, &straight_ckpt);
    let mut sp_1 = run_segment(None, 10, &mid_ckpt);
    let sp_2 = run_segment(Some(&mid_ckpt), 20, &split_ckpt);
    sp_1.extend(sp_2);

    let mut scalar_mismatches = 0usize;
    let mut max_abs_diff = 0.0f64;
    for (step, (a, b)) in s_all.iter().zip(&sp_1).enumerate() {
        for k in 0..5 {
            if a[k].to_bits() != b[k].to_bits() {
                scalar_mismatches += 1;
                max_abs_diff = max_abs_diff.max((a[k] as f64 - b[k] as f64).abs());
                println!("  mismatch step {} slot {}: straight={:e} split={:e}", step + 1, k, a[k], b[k]);
            }
        }
    }
    let bytes_a = std::fs::read(&straight_ckpt).unwrap();
    let bytes_b = std::fs::read(&split_ckpt).unwrap();
    let ckpt_byte_identical = bytes_a == bytes_b;
    let _ = std::fs::remove_dir_all(&base_dir);

    let pass = scalar_mismatches == 0 && ckpt_byte_identical;
    let report = json!({
        "pass": pass,
        "cfg": cfg.json(),
        "scalar_mismatches": scalar_mismatches,
        "max_scalar_abs_diff": max_abs_diff,
        "ckpt_bytes": bytes_a.len(),
        "ckpt_byte_identical": ckpt_byte_identical,
    });
    write_atomic(out_path, &serde_json::to_vec_pretty(&report).unwrap());
    println!("=== RESUME TEST PASS={pass} mismatches={scalar_mismatches} byte_identical={ckpt_byte_identical} -> {out_path} ===");
    assert!(pass, "bit-exact resume check failed");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| env_str("BB_MODE", "train"));
    match mode.as_str() {
        "selftest" => {
            let out = args.get(2).cloned().unwrap_or_else(|| {
                env_str(
                    "BB_SELFTEST_OUT",
                    "/tmp/opencode/threads3/backbone_bench/selftest.json",
                )
            });
            run_selftest(&out);
        }
        "probe125m" => {
            let out = args.get(2).cloned().unwrap_or_else(|| {
                "/tmp/opencode/threads3/backbone_bench/probe_125m.json".into()
            });
            run_probe_125m(&out);
        }
        "resumetest" => {
            let out = args.get(2).cloned().unwrap_or_else(|| {
                "/tmp/opencode/threads3/backbone_bench/resume_125m.json".into()
            });
            run_resume_test(&out);
        }
        "train" => run_train(),
        other => panic!("unknown mode `{other}`; expected selftest | train | probe125m | resumetest"),
    }
}
