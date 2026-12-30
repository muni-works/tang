//! lm thread, step 1: throughput of a plain RoPE + RMSNorm + SwiGLU
//! transformer LM (the `text_lm` graph, copied into `ir.rs` with a settable
//! SwiGLU width and RoPE base) at 125M-350M on the 3090. Synthetic tokens:
//! only speed and memory are measured here.
//!
//! Env: `LM_VOCAB LM_DIM LM_LAYERS LM_HEADS LM_FFH LM_SEQ LM_BATCH LM_STEPS
//! LM_MODE (f32 | tc | native) LM_PROFILE (1: time every kernel) LM_TAG LM_OUT`.
//! `f32`: `to_cuda_with(.., false)` (no tensor cores); `tc`:
//! `to_cuda_with(.., true)` (mma.sync TF32 / half tiles); `native`:
//! `Runtime::lower`. Writes `$LM_OUT/tput_<tag>.json`.
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod ir;
use ir::{input_index, lm_train, Arch, LmDims, LmOpts, SpinOpts};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.unif().max(1e-300), self.unif());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
}

fn gpu_mib() -> f64 {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output();
    let Ok(out) = out else { return -1.0 };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let mut it = l.split(',').map(str::trim);
            (it.next()? == pid).then(|| it.next()?.parse::<f64>().ok()).flatten()
        })
        .sum()
}

fn main() {
    let vocab: usize = env_or("LM_VOCAB", 32000);
    let d: usize = env_or("LM_DIM", 768);
    let layers: usize = env_or("LM_LAYERS", 12);
    let heads: usize = env_or("LM_HEADS", 12);
    let ffh: usize = env_or("LM_FFH", 2048);
    let seq: usize = env_or("LM_SEQ", 1024);
    let batch: usize = env_or("LM_BATCH", 4);
    let steps: usize = env_or("LM_STEPS", 10);
    let mode = std::env::var("LM_MODE").unwrap_or_else(|_| "tc".into());
    let tag = std::env::var("LM_TAG").unwrap_or_else(|_| format!("d{d}_l{layers}_t{seq}_b{batch}_{mode}"));
    let out_dir = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/lm".into());
    let mut opt = LmOpts::from_env();
    opt.ffh = ffh;

    let t0 = Instant::now();
    // `LM_ARCH=spin` with `LM_HYBRID=mask`: SpinBlocks (spin carry; frames, settle passes
    // `LM_PASSES`) at the set layers, RoPE blocks elsewhere (text thread's hybrid).
    // `LM_LOOP_RAND=R` (rope): the stack looped R times with shared weights.
    let arch = if std::env::var("LM_ARCH").as_deref() == Ok("spin") {
        Arch::Spin {
            fibers: env_or("LM_FIBERS", 16),
            passes: env_or("LM_PASSES", 2),
            reflections: env_or("LM_REFL", 4),
            ns_steps: env_or("LM_NS", 6),
            per_window: false,
            qk: false,
            opts: SpinOpts {
                ff: env_or("LM_FF", 2),
                ff_hidden: env_or("LM_FF_HIDDEN", ffh),
                heads: env_or("LM_AHEADS", 1),
                decay: env_or("LM_DECAY", 1) == 1,
                ..Default::default()
            },
        }
    } else {
        Arch::Rope
    };
    let dims = LmDims { arch, vocab, d_model: d, layers, batch, seq, heads, opt };
    let step = lm_train(&dims, 0.9, 0.95, 1e-8);
    let lm = &step.lm;
    let g = &lm.graph;
    let n_params: usize = lm.params.iter().map(|&p| numel(g.shape(p))).sum();
    let build_s = t0.elapsed().as_secs_f64();
    println!("params {n_params} ({:.1}M), graph nodes {}, built in {build_s:.1}s", n_params as f64 / 1e6, g.nodes().len());

    // inputs: weights N(0, 0.02) (gains 1, biases 0), RoPE tables, zeros elsewhere
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for node in g.nodes() {
        if let Op::Input(k) = node.op {
            if inputs.len() <= k {
                inputs.resize(k + 1, Vec::new());
            }
            inputs[k] = vec![0.0; numel(&node.shape)];
        }
    }
    for &p in &lm.params {
        let s: Vec<usize> = g.shape(p).iter().map(|x| x.n()).collect();
        let k = input_index(g, p);
        let v = &mut inputs[k];
        if s.len() == 1 {
            // gains and biases: 1 (values do not change the speed)
            v.iter_mut().for_each(|x| *x = 1.0);
        } else {
            v.iter_mut().for_each(|x| *x = (0.02 * rng.normal()) as f32);
        }
    }
    for (t, vals) in &lm.consts {
        inputs[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let outs = step.outputs();

    let rt = Runtime::cuda().expect("cuda");
    println!("backend: {}", rt.name());
    let t1 = Instant::now();
    let (cg, couts) = compile_with_barriers(g, &outs, &lm.boundaries);
    let program = match mode.as_str() {
        "native" => rt.lower(&cg, &couts),
        "f32" => cg.to_cuda_with(&couts, false),
        _ => cg.to_cuda_with(&couts, true),
    };
    let kernels = program.kernels.len();
    let mma_kernels = program.kernels.iter().filter(|k| k.source.contains("mma.sync")).count();
    // `LM_DUMP=i,j`: write kernel sources (and exit when `LM_DUMP_ONLY=1`)
    if let Ok(list) = std::env::var("LM_DUMP") {
        for i in list.split(',').filter_map(|x| x.parse::<usize>().ok()) {
            let k = &program.kernels[i];
            let shape: Vec<usize> = cg.shape(k.node).iter().map(|x| x.n()).collect();
            std::fs::write(format!("{out_dir}/kernel_{tag}_{i}.cu"), format!("// node {:?} shape {shape:?} points {} count {} wg {}\n{}", k.node, k.points, k.count, k.workgroup_size, k.source)).unwrap();
        }
        if env_or("LM_DUMP_ONLY", 0) == 1 {
            return;
        }
    }
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let mut prog = Program::new(&rt, program.clone(), &refs);
    let compile_s = t1.elapsed().as_secs_f64();
    println!("compiled {kernels} kernels ({mma_kernels} with mma.sync) in {compile_s:.1}s");
    drop(inputs);

    let input = |p: &Program, t: TensorId| p.input(input_index(g, t));
    let (tok, tgt, hyper) = (input(&prog, lm.tokens), input(&prog, lm.targets), input(&prog, step.hyper));
    let n = step.states.len();
    let swaps: Vec<(TensorId, TensorId)> = step
        .states
        .iter()
        .enumerate()
        .flat_map(|(i, s)| [(s.p, couts[1 + i]), (s.m, couts[1 + n + i]), (s.v, couts[1 + 2 * n + i])])
        .map(|(src, new)| (input(&prog, src), new))
        .collect();

    let mut x = vec![0f32; batch * seq];
    let mut y = vec![0f32; batch * seq];
    let mut times = Vec::new();
    let mut losses = Vec::new();
    let mut peak_mib = 0f64;
    for s in 0..steps {
        for i in 0..batch * seq {
            x[i] = (rng.next() % vocab as u64) as f32;
            y[i] = (rng.next() % vocab as u64) as f32;
        }
        let ts = Instant::now();
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
        let t = s as i32 + 1;
        prog.write(&rt, hyper, &[(1.0 - 0.9f64.powi(t)) as f32, (1.0 - 0.95f64.powi(t)) as f32, 3e-4]);
        prog.run(&rt);
        let loss = prog.read(&rt, couts[0])[0] as f64 / batch as f64;
        rt.sync();
        let dt = ts.elapsed().as_secs_f64();
        for &(old, new) in &swaps {
            prog.swap(old, new);
        }
        peak_mib = peak_mib.max(gpu_mib());
        println!("step {s} loss {loss:.4} {dt:.3}s mem {peak_mib:.0} MiB");
        times.push(dt);
        losses.push(loss);
    }
    // steady state: drop the first 2 steps
    let skip = 2.min(times.len().saturating_sub(1));
    let steady: Vec<f64> = times[skip..].to_vec();
    let mut sorted = steady.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let best = sorted[0];
    let tokens = (batch * seq) as f64;
    // training FLOPs per token: 6·(matmul params) + attention 6·2·L·T·d (causal counted full,
    // as the graph computes the full T×T scores)
    let emb = vocab * d;
    let matmul_params = n_params - emb; // the head counts, the gather does not
    // `LM_LOOP=r` applies the blocks r times: their FLOPs count r times. For
    // `LM_ARCH=spin` this formula is the RoPE-equivalent count (comparison only).
    let loops: usize = env_or("LM_LOOP", 1);
    let head = vocab * d + vocab;
    let flops_tok = 6.0 * (head + loops * (matmul_params - head)) as f64 + 12.0 * (loops * layers * seq * d) as f64;
    let tflops = |dt: f64| flops_tok * tokens / dt / 1e12;
    println!(
        "median {median:.3}s/step = {:.0} tok/s, {:.2} TFLOP/s (best {:.0} tok/s, {:.2} TFLOP/s), peak {peak_mib:.0} MiB",
        tokens / median,
        tflops(median),
        tokens / best,
        tflops(best)
    );

    // per-kernel profile: where the time goes
    let mut profile = Vec::new();
    if env_or("LM_PROFILE", 0) == 1 {
        let mut rows: Vec<(f64, usize, bool, u32)> = (0..kernels)
            .map(|i| {
                let ms = prog.time_kernel(&rt, i, 1);
                let k = &program.kernels[i];
                (ms, i, k.source.contains("mma.sync"), k.points)
            })
            .collect();
        let total: f64 = rows.iter().map(|r| r.0).sum();
        let mma: f64 = rows.iter().filter(|r| r.2).map(|r| r.0).sum();
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        println!("kernel sum {total:.1} ms, mma.sync kernels {mma:.1} ms");
        for r in rows.iter().take(25) {
            let node = program.kernels[r.1].node;
            let shape: Vec<usize> = cg.shape(node).iter().map(|x| x.n()).collect();
            println!("  k{:4} {:8.3} ms mma={} points {} shape {:?}", r.1, r.0, r.2, r.3, shape);
        }
        profile.push(format!(
            "{{\"kernel_sum_ms\": {total:.3}, \"mma_ms\": {mma:.3}, \"top\": [{}]}}",
            rows.iter()
                .take(40)
                .map(|r| {
                    let node = program.kernels[r.1].node;
                    let shape: Vec<usize> = cg.shape(node).iter().map(|x| x.n()).collect();
                    format!("{{\"k\": {}, \"ms\": {:.4}, \"mma\": {}, \"shape\": {:?}}}", r.1, r.0, r.2, shape)
                })
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    let json = format!(
        "{{\"tag\": \"{tag}\", \"mode\": \"{mode}\", \"arch\": \"{}\", \"hybrid\": \"{}\", \"passes\": \"{}\", \"loop_rand\": \"{}\", \"loop\": {loops}, \"vocab\": {vocab}, \"d_model\": {d}, \"layers\": {layers}, \"heads\": {heads}, \"ffh\": {ffh}, \"seq\": {seq}, \"batch\": {batch}, \"params\": {n_params}, \"kernels\": {kernels}, \"mma_kernels\": {mma_kernels}, \"compile_s\": {compile_s:.1}, \"build_s\": {build_s:.1}, \"step_s\": {times:?}, \"loss\": {losses:?}, \"median_step_s\": {median:.4}, \"tok_per_s\": {:.1}, \"tok_per_s_best\": {:.1}, \"flops_per_token\": {flops_tok:.4e}, \"tflops\": {:.3}, \"tflops_best\": {:.3}, \"peak_mib\": {peak_mib:.0}, \"profile\": {}}}\n",
        std::env::var("LM_ARCH").unwrap_or("rope".into()),
        std::env::var("LM_HYBRID").unwrap_or_default(),
        std::env::var("LM_PASSES").unwrap_or_default(),
        std::env::var("LM_LOOP_RAND").unwrap_or_default(),
        tokens / median,
        tokens / best,
        tflops(median),
        tflops(best),
        profile.first().cloned().unwrap_or("null".into()),
    );
    let path = format!("{out_dir}/tput_{tag}.json");
    std::fs::write(&path, json).unwrap();
    println!("wrote {path}");
}
