//! Multi-Head Relational `CascadePtr` — Phase 1 Selftest/Probe & Phase 2 enwik8 Trainer.
//!
//! Usage:
//!   cascade_ptr selftest [out.json]   # Run all 4 Phase 1 checks (causality, parity+grad, params, byte-chain probe)
//!   cascade_ptr probe [out.json]      # Run Embedded Byte-Chain Depth Probe only
//!   cascade_ptr train                 # Train & evaluate on enwik8 (exact text_lm Gate 1 split/schedule)

use std::time::Instant;

use serde_json::{json, Value};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Parameter, Rng};

mod ir;
use ir::{
    input_index, lm_forward, lm_forward_stream, lm_train, LmGraph, ModelCfg, ParamSpec,
    StreamGraph, N_BLK,
};

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn to_f32(v: &[Vec<f64>]) -> Vec<Vec<f32>> {
    v.iter()
        .map(|x| x.iter().map(|&y| y as f32).collect())
        .collect()
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&y| y as f64).collect()
}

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
        assert_eq!(out[k].len(), v.len(), "input {k} length mismatch");
        out[k] = v.clone();
    }
    out
}

fn weights_of(lm: &LmGraph, params: &[Vec<f64>]) -> Vec<(TensorId, Vec<f64>)> {
    assert_eq!(lm.params.len(), params.len(), "parameter count mismatch");
    let mut set: Vec<(TensorId, Vec<f64>)> = lm
        .params
        .iter()
        .copied()
        .zip(params.iter().cloned())
        .collect();
    set.extend(lm.consts.iter().cloned());
    set
}

fn stream_weights_of(sg: &StreamGraph, params: &[Vec<f64>]) -> Vec<(TensorId, Vec<f64>)> {
    assert_eq!(sg.params.len(), params.len(), "stream parameter count mismatch");
    let mut set: Vec<(TensorId, Vec<f64>)> = sg
        .params
        .iter()
        .copied()
        .zip(params.iter().cloned())
        .collect();
    set.extend(sg.consts.iter().cloned());
    set
}

fn cuda() -> Runtime {
    let rt = Runtime::cuda().expect("needs CUDA backend (--features cuda)");
    println!("backend: {:?} — {}", rt.kind(), rt.name());
    rt
}

/// Same compiler pass pipeline as `tang_bench::ir_model::compile_with_barriers`,
/// skipping `stabilize_softmax` (all softmaxes in `ir.rs` are already explicitly
/// max-stabilized, and `stabilize_softmax` panics in `eliminate_dead` on graphs
/// with shared/joint max-reductions — documented in NOTES.md).
fn compile_cp(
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

fn compile(
    rt: &Runtime,
    g: &TensorGraph,
    outs: &[TensorId],
    barriers: &[TensorId],
    inputs: &[Vec<f64>],
) -> (Program, Vec<TensorId>) {
    let t0 = Instant::now();
    let (cg, couts) = compile_cp(g, outs, barriers);
    let inputs = to_f32(inputs);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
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

/// Deterministic initialization matching `text_lm` conventions for RoPE layers, embedding, head,
/// and principled initialization for `CascadePtr` memory, relational mixer, lock-in gate & cleanup.
fn init_params(cfg: &ModelCfg, specs: &[ParamSpec], seed: u64) -> Vec<Vec<f64>> {
    let randn = |shape: &[usize], s: u64, scale: f64| -> Vec<f64> {
        let p = Parameter::<f64>::randn(Shape::from_slice(shape), s);
        p.data.data().iter().map(|v| v * scale).collect()
    };
    let mut out = Vec::with_capacity(specs.len());
    for (idx, sp) in specs.iter().enumerate() {
        let s = 1000 + seed * 97 + idx as u64 * 13;
        let n: usize = sp.shape.iter().product();
        let name = sp.name.as_str();
        let vals = if name == "embedding" {
            randn(&sp.shape, 200 + seed, 0.35)
        } else if name == "final_norm" {
            vec![1.0; n]
        } else if name == "head_w" {
            randn(&sp.shape, 300 + seed, 0.35)
        } else if name == "head_b" {
            vec![0.0; n]
        } else if name.ends_with(".rms1")
            || name.ends_with(".rms2")
            || name.ends_with(".rms_mem")
            || name.ends_with(".rms_slot")
            || name.ends_with(".rms_rel")
        {
            vec![1.0; n]
        } else if name.ends_with(".b_gate")
            || name.ends_with(".b_up")
            || name.ends_with(".b_down")
            || name.ends_with(".mem_bias")
            || name.ends_with(".w_gate_u")
        {
            vec![0.0; n]
        } else if name.ends_with(".mem_scalars") {
            // [tau_raw, r_raw, lambda_raw, g12_raw, g23_raw, r1_raw, r2_raw, r3_raw]
            vec![1.5, 0.0, 2.0, -0.85, -1.4, 1.73, 3.5, 6.2]
        } else if name.ends_with(".m_rel") {
            // Identity + small symmetry-breaking perturbation for H x H relational composition
            let h = cfg.heads;
            let mut v = randn(&sp.shape, s, 0.05);
            for i in 0..h {
                v[i * h + i] += 1.0;
            }
            v
        } else if name.ends_with(".w_gate_ev") {
            vec![0.1, 0.1]
        } else if name.ends_with(".b_round") {
            // Open for r=1,2 and conservative for r=3,4 to freeze settled tokens
            match n {
                1 => vec![1.5],
                2 => vec![1.5, 0.0],
                3 => vec![1.5, 0.5, -1.0],
                4 => vec![1.0, 1.0, 0.5, 0.5], // Fix 4: all rounds open at init (was [1.5, 1.0, -0.5, -1.5])
                _ => (0..n).map(|r| 1.5 - r as f64).collect(),
            }
        } else if name.ends_with(".log_beta") {
            // Annealed inverse temperatures across rounds
            match n {
                1 => vec![4.0],
                2 => vec![2.0, 8.0],
                3 => vec![2.0, 6.0, 12.0],
                4 => vec![2.0, 4.0, 8.0, 14.0],
                _ => (0..n).map(|r| 2.0 * (1.0 + r as f64)).collect(),
            }
        } else if name.ends_with(".clean_raw") {
            vec![-2.0; n]
        } else if name.ends_with(".w_write") || name.ends_with(".b_write") {
            // Fix 2: write gate sigmoid(0) = 0.5 at init
            vec![0.0; n]
        } else {
            randn(&sp.shape, s, 1.0)
        };
        assert_eq!(vals.len(), n, "init len mismatch for {name}");
        out.push(vals);
    }
    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn rel_err(a: &[f64], b: &[f64]) -> f64 {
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

// ─── Phase 1 Checks ─────────────────────────────────────────────────────────

/// Check 1: Zero-Future-Leak Causality Audit across ALL K=4 rounds and chunk boundaries.
/// Selftest configs honour CP_MULTI_SUP (unset = the config's own default, multi-round sup ON) so both loss paths can be checked.
fn selftest_cfg(mut c: ModelCfg) -> ModelCfg {
    if let Ok(v) = std::env::var("CP_MULTI_SUP") {
        c.multi_sup = v != "0";
    }
    c
}

fn check_causality(rt: &Runtime) -> Value {
    println!("\n=== [Check 1] Zero-Future-Leak Causality Audit ===");
    // 1A. Full 2.76M model on CUDA (B=1, T=128, B_c=64, testing t = 31, 63, 64, 95)
    let cfg = selftest_cfg(ModelCfg::full_enwik8(4));
    let t = 128usize;
    let lm = lm_forward(&cfg, 1, t, 0);
    let params = init_params(&cfg, &lm.param_specs, 1);
    let mut rng = Rng::new(777);
    let base_toks: Vec<f64> = (0..t).map(|_| ((rng.next_u64() >> 20) % 256) as f64).collect();
    let base_tgts: Vec<f64> = (0..t).map(|_| ((rng.next_u64() >> 20) % 256) as f64).collect();

    let mut set = weights_of(&lm, &params);
    set.push((lm.tokens, base_toks.clone()));
    set.push((lm.targets, base_tgts.clone()));
    let inputs = inputs_of(&lm.graph, &set);

    let outs = lm.round_logits.clone();
    let (prog, couts) = compile(rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let tok_in = prog.input(input_index(&lm.graph, lm.tokens));
    prog.run(rt);
    let base_rounds: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(rt, *o))).collect();

    let cutoffs = [31usize, 63, 64, 95];
    let mut per_cutoff = Vec::new();
    let mut overall_max = 0.0f64;

    for &cut in &cutoffs {
        let mut pert_toks = base_toks.clone();
        for pos in (cut + 1)..t {
            pert_toks[pos] = ((base_toks[pos] as usize + 73 + pos * 7) % 256) as f64;
        }
        let pert_f32: Vec<f32> = pert_toks.iter().map(|&v| v as f32).collect();
        prog.write(rt, tok_in, &pert_f32);
        prog.run(rt);
        let pert_rounds: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(rt, *o))).collect();

        let mut round_diffs = Vec::new();
        let mut future_diffs = Vec::new();
        for r in 0..cfg.k_rounds {
            let prefix_len = (cut + 1) * cfg.vocab;
            let diff_prefix = max_abs_diff(&base_rounds[r][..prefix_len], &pert_rounds[r][..prefix_len]);
            let diff_future = max_abs_diff(&base_rounds[r][prefix_len..], &pert_rounds[r][prefix_len..]);
            overall_max = overall_max.max(diff_prefix);
            round_diffs.push(diff_prefix);
            future_diffs.push(diff_future);
        }
        println!(
            "  CUDA T=128 cutoff t={cut:<2} (perturb {}..127): prefix max_abs_diff per round = {:?} (future diff = {:.3e})",
            cut + 1,
            round_diffs,
            future_diffs.last().copied().unwrap_or(0.0)
        );
        per_cutoff.push(json!({
            "cutoff_t": cut,
            "perturbed_range": format!("{}..{}", cut + 1, t - 1),
            "prefix_max_abs_diff_by_round": round_diffs,
            "future_max_abs_diff_by_round": future_diffs,
            "passed": round_diffs.iter().all(|&d| d < 1e-6),
        }));
    }

    // 1B. Also verify on CPU f64 interpreter (tiny_selftest, T=32, chunk boundary 15 -> 16)
    let tiny = selftest_cfg(ModelCfg::tiny_selftest());
    let lm_t = lm_forward(&tiny, 1, 32, 0);
    let p_t = init_params(&tiny, &lm_t.param_specs, 2);
    let t_base: Vec<f64> = (0..32).map(|i| (i * 5 % tiny.vocab) as f64).collect();
    let t_tgts: Vec<f64> = (0..32).map(|i| ((i * 5 + 1) % tiny.vocab) as f64).collect();
    let mut set_t = weights_of(&lm_t, &p_t);
    set_t.push((lm_t.tokens, t_base.clone()));
    set_t.push((lm_t.targets, t_tgts.clone()));
    let ins_base = inputs_of(&lm_t.graph, &set_t);
    let out_base = lm_t.graph.eval(&ins_base, &lm_t.round_logits);
    let mut f64_max = 0.0f64;
    for cut in [7usize, 15, 16, 23] {
        let mut ins_p = ins_base.clone();
        let mut tp = t_base.clone();
        for pos in (cut + 1)..32 {
            tp[pos] = ((tp[pos] as usize + 11) % tiny.vocab) as f64;
        }
        ins_p[input_index(&lm_t.graph, lm_t.tokens)] = tp;
        let out_p = lm_t.graph.eval(&ins_p, &lm_t.round_logits);
        for r in 0..tiny.k_rounds {
            let plen = (cut + 1) * tiny.vocab;
            let d = max_abs_diff(&out_base[r][..plen], &out_p[r][..plen]);
            f64_max = f64_max.max(d);
        }
    }
    println!("  CPU f64 T=32 (cutoffs 7,15,16,23) max prefix diff across all K=4 rounds: {f64_max:.3e}");
    let passed = overall_max < 1e-6 && f64_max < 1e-12;
    println!("  [Check 1] PASSED = {passed}");
    json!({
        "passed": passed,
        "cuda_full_T128_max_prefix_diff": overall_max,
        "cpu_f64_T32_max_prefix_diff": f64_max,
        "threshold": 1e-6,
        "cutoffs": per_cutoff,
    })
}

/// Check 2: f64 Interpreter vs CUDA Parity, Finite-Diff Gradient Check, and Streaming Parity.
fn check_parity_and_grads(rt: &Runtime) -> Value {
    println!("\n=== [Check 2] f64 Interpreter vs CUDA Parity + Finite-Diff Gradient + Streaming Parity ===");
    let tiny = selftest_cfg(ModelCfg::tiny_selftest());
    let (b, t) = (2usize, 32usize);
    let step = lm_train(&tiny, b, t, 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let params = init_params(&tiny, &lm.param_specs, 3);
    let mut rng = Rng::new(1234);
    let toks: Vec<f64> = (0..b * t).map(|_| ((rng.next_u64() >> 20) % tiny.vocab as u64) as f64).collect();
    let tgts: Vec<f64> = (0..b * t).map(|_| ((rng.next_u64() >> 20) % tiny.vocab as u64) as f64).collect();

    let mut set = weights_of(lm, &params);
    set.push((lm.tokens, toks.clone()));
    set.push((lm.targets, tgts.clone()));
    set.push((step.hyper, vec![1.0, 1.0, 0.0]));
    let inputs = inputs_of(&lm.graph, &set);

    let mut outs = vec![lm.loss, lm.logits];
    outs.extend(&step.grads);

    let t0 = Instant::now();
    let got_f64 = lm.graph.eval(&inputs, &outs);
    println!("  f64 interpreter eval ({} params tensors): {:.2}s", params.len(), t0.elapsed().as_secs_f64());

    let (prog, couts) = compile(rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    prog.run(rt);
    let got_cuda: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(rt, *o))).collect();

    let loss_diff = (got_f64[0][0] - got_cuda[0][0]).abs();
    let loss_rel = loss_diff / got_f64[0][0].abs().max(1e-12);
    let logits_max_abs = max_abs_diff(&got_f64[1], &got_cuda[1]);
    let logits_rel = rel_err(&got_cuda[1], &got_f64[1]);

    let mut worst_grad_rel = 0.0f64;
    let mut worst_grad_name = String::new();
    for (i, sp) in lm.param_specs.iter().enumerate() {
        let e = rel_err(&got_cuda[2 + i], &got_f64[2 + i]);
        if e > worst_grad_rel {
            worst_grad_rel = e;
            worst_grad_name = sp.name.clone();
        }
    }
    println!(
        "  f64 vs CUDA (tiny T=32, K=4): loss_rel={loss_rel:.3e}, logits_rel={logits_rel:.3e} (max_abs={logits_max_abs:.3e}), worst_grad_rel={worst_grad_rel:.3e} ({worst_grad_name})"
    );

    // Central finite-difference gradient check on f64 interpreter across EVERY parameter tensor
    let eps = 1e-5;
    let mut fd_max_rel = 0.0f64;
    let mut fd_worst_name = String::new();
    let mut fd_checked = 0usize;
    let mut fd_details = Vec::new();
    let lm_fwd = lm_forward(&tiny, b, t, 0);
    let mut set_fwd = weights_of(&lm_fwd, &params);
    set_fwd.push((lm_fwd.tokens, toks.clone()));
    set_fwd.push((lm_fwd.targets, tgts.clone()));
    let mut ins_fwd = inputs_of(&lm_fwd.graph, &set_fwd);

    for (pi, sp) in lm.param_specs.iter().enumerate() {
        let p_in = input_index(&lm_fwd.graph, lm_fwd.params[pi]);
        let grad_ad = &got_f64[2 + pi];
        let n = grad_ad.len();
        // Check the coordinate with largest |grad_ad| (plus index 0 for small tensors like mem_scalars/b_round)
        let mut best_k = 0usize;
        let mut best_mag = -1.0f64;
        for (k, &g) in grad_ad.iter().enumerate() {
            if g.abs() > best_mag {
                best_mag = g.abs();
                best_k = k;
            }
        }
        let coords: Vec<usize> = if n <= 16 {
            (0..n).collect()
        } else {
            vec![best_k]
        };
        let mut tensor_max_rel = 0.0f64;
        for k in coords {
            let orig = ins_fwd[p_in][k];
            ins_fwd[p_in][k] = orig + eps;
            let lp = lm_fwd.graph.eval(&ins_fwd, &[lm_fwd.loss])[0][0];
            ins_fwd[p_in][k] = orig - eps;
            let lm_v = lm_fwd.graph.eval(&ins_fwd, &[lm_fwd.loss])[0][0];
            ins_fwd[p_in][k] = orig;
            let fd = (lp - lm_v) / (2.0 * eps);
            let ad = grad_ad[k];
            let err = (fd - ad).abs() / ad.abs().max(fd.abs()).max(1e-6);
            if err > 1e-4 {
                println!(
                    "    [FD mismatch] {}[{k}]: ad={ad:.6e}, fd={fd:.6e}, rel_err={err:.3e}",
                    sp.name
                );
            }
            tensor_max_rel = tensor_max_rel.max(err);
            fd_checked += 1;
        }
        if tensor_max_rel > fd_max_rel {
            fd_max_rel = tensor_max_rel;
            fd_worst_name = sp.name.clone();
        }
        if sp.name.starts_with("L2.") {
            fd_details.push(json!({
                "param": sp.name,
                "max_rel_err": tensor_max_rel,
            }));
        }
    }
    println!(
        "  Finite-diff grad check ({fd_checked} coords across all {} tensors): max_rel={fd_max_rel:.3e} (worst: {fd_worst_name})",
        lm.param_specs.len()
    );

    // Streaming vs Full-Window exact equivalence on FULL 2.76M model (B=1, T=128 = 2 chunks of 64)
    let full = selftest_cfg(ModelCfg::full_enwik8(4));
    let lm_full = lm_forward(&full, 1, 128, 0);
    let p_full = init_params(&full, &lm_full.param_specs, 1);
    let toks128: Vec<f64> = (0..128).map(|i| ((i * 37 + 13) % 256) as f64).collect();
    let tgts128: Vec<f64> = (0..128).map(|i| ((i * 37 + 14) % 256) as f64).collect();
    let mut set_f = weights_of(&lm_full, &p_full);
    set_f.push((lm_full.tokens, toks128.clone()));
    set_f.push((lm_full.targets, tgts128.clone()));
    let ins_f = inputs_of(&lm_full.graph, &set_f);
    let (prog_f, couts_f) = compile(rt, &lm_full.graph, &[lm_full.nll], &lm_full.boundaries, &ins_f);
    prog_f.run(rt);
    let nll_full = to_f64(&prog_f.read(rt, couts_f[0]));
    drop(prog_f);

    let sg = lm_forward_stream(&full, 1, 128);
    let nll_stream = run_stream_single(rt, &sg, &full, &p_full, &toks128, &tgts128);
    let stream_max_abs = max_abs_diff(&nll_full, &nll_stream);
    let stream_rel = rel_err(&nll_stream, &nll_full);
    println!("  Streaming vs Full T=128 parity (full 2.76M model): max_abs_nll={stream_max_abs:.3e}, rel={stream_rel:.3e}");

    let passed = loss_rel <= 1e-4
        && logits_rel <= 1e-4
        && worst_grad_rel <= 1e-4
        && fd_max_rel <= 1e-4
        && stream_max_abs <= 1e-4;
    println!("  [Check 2] PASSED = {passed}");
    json!({
        "passed": passed,
        "threshold": 1e-4,
        "f64_vs_cuda_loss_rel": loss_rel,
        "f64_vs_cuda_logits_rel": logits_rel,
        "f64_vs_cuda_logits_max_abs": logits_max_abs,
        "f64_vs_cuda_worst_grad_rel": worst_grad_rel,
        "f64_vs_cuda_worst_grad_param": worst_grad_name,
        "finite_diff_coords_checked": fd_checked,
        "finite_diff_max_rel": fd_max_rel,
        "finite_diff_worst_param": fd_worst_name,
        "finite_diff_cascade_layer": fd_details,
        "stream_vs_full_T128_max_abs_nll": stream_max_abs,
        "stream_vs_full_T128_rel": stream_rel,
    })
}

fn init_q_prec_f32(batch: usize, blk: usize) -> Vec<f32> {
    let mut q = vec![0.0f32; batch * N_BLK * blk * blk];
    for b in 0..batch {
        for m in 0..N_BLK {
            for i in 0..blk {
                q[((b * N_BLK + m) * blk + i) * blk + i] = 1.0;
            }
        }
    }
    q
}

fn run_stream_single(
    rt: &Runtime,
    sg: &StreamGraph,
    cfg: &ModelCfg,
    params: &[Vec<f64>],
    toks: &[f64],
    tgts: &[f64],
) -> Vec<f64> {
    let bc = cfg.chunk_size;
    let mut outs = vec![sg.nll];
    for &(_, _, ko, vo) in &sg.kv_caches {
        outs.push(ko);
        outs.push(vo);
    }
    if let Some(mo) = sg.mem_out {
        outs.extend(mo);
    }
    let ins = inputs_of(&sg.graph, &stream_weights_of(sg, params));
    let (mut prog, couts) = compile(rt, &sg.graph, &outs, &sg.boundaries, &ins);
    let tok_i = prog.input(input_index(&sg.graph, sg.tokens));
    let tgt_i = prog.input(input_index(&sg.graph, sg.targets));
    let vl_i = prog.input(input_index(&sg.graph, sg.valid_len));
    let ma_i = prog.input(input_index(&sg.graph, sg.mem_active));

    let mut kv_swaps = Vec::new();
    let mut idx = 1usize;
    for &(ki, vi, _, _) in &sg.kv_caches {
        let ki_id = prog.input(input_index(&sg.graph, ki));
        let vi_id = prog.input(input_index(&sg.graph, vi));
        kv_swaps.push((ki_id, couts[idx]));
        kv_swaps.push((vi_id, couts[idx + 1]));
        idx += 2;
    }
    let mut mem_swaps = Vec::new();
    if let Some(mi) = sg.mem_in {
        for j in 0..4 {
            let mi_id = prog.input(input_index(&sg.graph, mi[j]));
            mem_swaps.push((mi_id, couts[idx + j]));
        }
    }

    // Initialize Q_prec = I for chunk 0
    if let Some(mi) = sg.mem_in {
        let q_id = prog.input(input_index(&sg.graph, mi[3]));
        prog.write(rt, q_id, &init_q_prec_f32(1, cfg.blk()));
    }

    let mut out_nll = Vec::with_capacity(toks.len());
    let n_chunks = toks.len() / bc;
    for c in 0..n_chunks {
        let x: Vec<f32> = toks[c * bc..(c + 1) * bc].iter().map(|&v| v as f32).collect();
        let y: Vec<f32> = tgts[c * bc..(c + 1) * bc].iter().map(|&v| v as f32).collect();
        let valid = ((c * bc).min(128)) as f32;
        let active = if c > 0 { 1.0f32 } else { 0.0f32 };
        prog.write(rt, tok_i, &x);
        prog.write(rt, tgt_i, &y);
        prog.write(rt, vl_i, &[valid]);
        prog.write(rt, ma_i, &[active]);
        prog.run(rt);
        let nll_c = prog.read(rt, couts[0]);
        out_nll.extend(nll_c.iter().map(|&v| v as f64));
        for &(old, new) in &kv_swaps {
            prog.swap(old, new);
        }
        for &(old, new) in &mem_swaps {
            prog.swap(old, new);
        }
    }
    out_nll
}

/// Check 3: Exact Parameter Budget & 3-Bank Memory State-Byte Breakdown.
fn check_param_budget() -> Value {
    println!("\n=== [Check 3] Exact Parameter Budget & State-Byte Breakdown ===");
    let cfg = selftest_cfg(ModelCfg::full_enwik8(4));
    let lm = lm_forward(&cfg, 1, 128, 0);
    let mut total = 0usize;
    let mut by_group = std::collections::BTreeMap::<String, usize>::new();
    let mut per_tensor = Vec::new();
    for sp in &lm.param_specs {
        let n: usize = sp.shape.iter().product();
        total += n;
        let group = if sp.name.starts_with("L2.") {
            if sp.name.contains("mem") || sp.name.contains("mk") || sp.name.contains("mv") || sp.name.contains("slot") {
                "L2_cascade_memory"
            } else if sp.name.contains("rel") || sp.name.contains("gate_u") || sp.name.contains("gate_ev") || sp.name.contains("b_round") || sp.name.contains("log_beta") || sp.name.contains("clean_raw") {
                "L2_relational_ptr"
            } else {
                "L2_ffn"
            }
        } else if sp.name.starts_with("L") {
            "L0_L1_L3_rope"
        } else {
            "embed_norm_head"
        };
        *by_group.entry(group.to_string()).or_insert(0) += n;
        per_tensor.push(json!({"name": sp.name, "shape": sp.shape, "scalars": n}));
    }

    let target = 2_761_984usize;
    let lo = 2_748_174usize;
    let hi = 2_775_794usize;
    let delta = total as i64 - target as i64;
    let pct = 100.0 * delta as f64 / target as f64;
    let passed = total >= lo && total <= hi;
    let sb = cfg.state_bytes_breakdown();
    println!("  Total learned scalar params: {total} (target {target}, delta {delta:+} = {pct:+.4}%, window [{lo}, {hi}])");
    println!("  Breakdown by group: {by_group:?}");
    println!(
        "  3-Bank Bierman state per sequence: W_1,W_2,W_3 = 3x({}x{}) = {} f32, Q_prec = {}x({}x{}) = {} f32 => {} f32 = {} bytes ({:.2} KB)",
        sb.d_v, sb.d_k, sb.banks_total_floats, sb.n_blk, sb.blk, sb.blk, sb.prec_floats, sb.total_floats, sb.total_bytes_f32, sb.total_bytes_f32 as f64 / 1024.0
    );
    println!("  [Check 3] PASSED = {passed}");
    json!({
        "passed": passed,
        "total_params": total,
        "target_params": target,
        "allowed_range": [lo, hi],
        "delta_from_target": delta,
        "delta_pct": pct,
        "uncounted_tables": 0,
        "by_group": by_group,
        "memory_state_breakdown": {
            "design": "3-bank (Fast/Med/Slow) W_1,W_2,W_3 + 2x(16x16) block-diagonal SPD precision Q=P^-1 (d_k=32, d_v=64, R=32 virtual slots)",
            "d_k": sb.d_k,
            "d_v": sb.d_v,
            "n_blk": sb.n_blk,
            "blk": sb.blk,
            "r_slots": sb.r_slots,
            "banks_f32": sb.banks_total_floats,
            "precision_f32": sb.prec_floats,
            "total_f32_per_seq": sb.total_floats,
            "total_bytes_f32_per_seq": sb.total_bytes_f32,
        },
        "tensors": per_tensor,
    })
}

// ─── Check 4: Embedded Byte-Chain Depth Probe (d1..d12 across chunk-64) ─────

/// Generate one zero-shortcut synthetic byte-chain sequence of length `T = 128`:
/// - Contains TWO completely disjoint equal-depth chains `A: a_0->...->a_D` and `B: b_0->...->b_D`
///   of identical depth `D in 1..=12`, so neither sink can be identified structurally without tracing hops.
/// - Chunk 0 (0..64): 16 shuffled 4-byte clauses `x=y;` containing the first `ceil(D/2)` edges of BOTH A and B
///   plus disjoint distractor edges.
/// - Chunk 1 (64..120): 14 shuffled 4-byte clauses `x=y;` containing the remaining `floor(D/2)` edges of BOTH A and B
///   plus disjoint distractor edges.
/// - Queries (120..128): two disjoint queries `?r1=s1?r2=s2` (one for chain A, one for chain B, random order),
///   with ZERO answer leakage before each query. Eval scores ONLY Query 1 (pos 122) so Query 2 cannot aid elimination.
fn gen_byte_chain_sample(rng: &mut Rng, force_depth: Option<usize>) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize, u8) {
    let depth = force_depth.unwrap_or_else(|| 1 + ((rng.next_u64() >> 20) as usize % 12));
    // 52 distinct ASCII variable letters: 'a'..'z' and 'A'..'Z'
    let mut alpha: Vec<u8> = (b'a'..=b'z').chain(b'A'..=b'Z').collect();
    for i in (1..alpha.len()).rev() {
        let j = ((rng.next_u64() >> 20) as usize) % (i + 1);
        alpha.swap(i, j);
    }
    let chain_a: Vec<u8> = alpha[..=depth].to_vec();
    let chain_b: Vec<u8> = alpha[depth + 1..=2 * depth + 1].to_vec();
    let unused: Vec<u8> = alpha[2 * depth + 2..].to_vec();

    let mut edges_c0: Vec<(u8, u8)> = Vec::new();
    let mut edges_c1: Vec<(u8, u8)> = Vec::new();
    let n_in_c0 = (depth + 1) / 2; // ceil(D/2) >= 1
    for i in 0..depth {
        if i < n_in_c0 {
            edges_c0.push((chain_a[i], chain_a[i + 1]));
            edges_c0.push((chain_b[i], chain_b[i + 1]));
        } else {
            edges_c1.push((chain_a[i], chain_a[i + 1]));
            edges_c1.push((chain_b[i], chain_b[i + 1]));
        }
    }

    // Disjoint distractor edges (using unused alphabet only, forming clean 1-to-1 edges)
    let mut u_idx = 0usize;
    let mut next_dist = |rng: &mut Rng| -> (u8, u8) {
        if u_idx + 1 < unused.len() {
            let pair = (unused[u_idx], unused[u_idx + 1]);
            u_idx += 2;
            pair
        } else {
            let k = unused[((rng.next_u64() >> 20) as usize) % unused.len()];
            let v = unused[((rng.next_u64() >> 20) as usize) % unused.len()];
            (k, v)
        }
    };
    while edges_c0.len() < 16 {
        edges_c0.push(next_dist(rng));
    }
    while edges_c1.len() < 14 {
        edges_c1.push(next_dist(rng));
    }
    for list in [&mut edges_c0, &mut edges_c1] {
        for i in (1..list.len()).rev() {
            let j = ((rng.next_u64() >> 20) as usize) % (i + 1);
            list.swap(i, j);
        }
    }

    let mut bytes = Vec::with_capacity(129);
    for (k, v) in &edges_c0 {
        bytes.extend_from_slice(&[*k, b'=', *v, b';']);
    }
    assert_eq!(bytes.len(), 64);
    for (k, v) in &edges_c1 {
        bytes.extend_from_slice(&[*k, b'=', *v, b';']);
    }
    assert_eq!(bytes.len(), 120);

    // Randomize order of Chain A and Chain B queries (zero leakage between them)
    let swap_ab = (rng.next_u64() >> 20) & 1 == 1;
    let (q1_src, q1_ans, q2_src, q2_ans) = if swap_ab {
        (chain_b[0], chain_b[depth], chain_a[0], chain_a[depth])
    } else {
        (chain_a[0], chain_a[depth], chain_b[0], chain_b[depth])
    };
    bytes.extend_from_slice(&[b'?', q1_src, b'=', q1_ans, b'?', q2_src, b'=', q2_ans, b';']);
    assert_eq!(bytes.len(), 129);

    let toks: Vec<f32> = bytes[..128].iter().map(|&b| b as f32).collect();
    let tgts: Vec<f32> = bytes[1..129].iter().map(|&b| b as f32).collect();
    let mut mask = vec![0.0f32; 128];
    mask[122] = 1.0; // Query 1 '=' -> target q1_ans
    mask[126] = 1.0; // Query 2 '=' -> target q2_ans
    (toks, tgts, mask, depth, 122, q1_ans)
}

/// Probe v2 (CP_PROBE_V=2): dense multi-query pointer chains, built because v1 (2 supervised bytes per sample) stayed at
/// chance for every arm incl. the rope TF at 1200 and 6000 steps.
/// - Bytes 0..90: 30 shuffled 3-byte clauses `kv,` (edge k -> v), straddling the chunk-64 boundary. The edges form 3 disjoint
///   chains over a shuffled 52-letter alphabet: one of 12 edges (so depth 12 always exists) and two splitting the other 18.
/// - Bytes 90..126: 12 queries `D s a` (D = b'0'+d, d in 1..=12 hops, s a chain node, a = f^d(s)); the position of `s` is
///   supervised to predict `a`. Bytes 126..129 are '.' padding. All 12 answers in a sample are distinct letters.
/// - Training draws d uniform 1..=12; eval (force_all) puts exactly one query of each depth 1..12 in every sample.
/// Returns (toks, tgts, mask, [(pos, depth, ans)]).
/// CP_PROBE_MAXD (default 12): training queries draw d in 1..=MAXD (eval still covers 1..12).
/// CP_PROBE_CURRIC=N (default 0 = off): depth curriculum; at training step s the max depth is 1 + s / N (capped by MAXD),
/// training d uniform over the unlocked depths. Set per step by the probe loop through PROBE_CUR_MAXD.
static PROBE_CUR_MAXD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(12);
fn probe_maxd() -> usize {
    env_or("CP_PROBE_MAXD", 12usize)
        .min(PROBE_CUR_MAXD.load(std::sync::atomic::Ordering::Relaxed))
        .clamp(1, 12)
}

fn gen_chain_v2(rng: &mut Rng, force_all: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, usize, u8)>) {
    let r = |rng: &mut Rng, n: usize| ((rng.next_u64() >> 20) as usize) % n;
    let mut alpha: Vec<u8> = (b'a'..=b'z').chain(b'A'..=b'Z').collect();
    for i in (1..alpha.len()).rev() {
        let j = r(rng, i + 1);
        alpha.swap(i, j);
    }
    let l2 = 4 + r(rng, 11); // 4..=14
    let lens = [12usize, l2, 18 - l2];
    let mut chains: Vec<Vec<u8>> = Vec::new();
    let mut at = 0usize;
    for &l in &lens {
        chains.push(alpha[at..at + l + 1].to_vec());
        at += l + 1;
    }
    let mut edges: Vec<(u8, u8)> = chains.iter().flat_map(|c| c.windows(2).map(|w| (w[0], w[1]))).collect();
    assert_eq!(edges.len(), 30);
    for i in (1..edges.len()).rev() {
        let j = r(rng, i + 1);
        edges.swap(i, j);
    }
    let mut bytes = Vec::with_capacity(129);
    for (k, v) in &edges {
        bytes.extend_from_slice(&[*k, *v, b',']);
    }
    let mut depths: Vec<usize> = if force_all { (1..=12).collect() } else { (0..12).map(|_| 1 + r(rng, probe_maxd())).collect() };
    // Place deepest queries first (they have the fewest distinct answers); if a training depth has no distinct
    // answer left, it drops by one hop until one exists. Query order in the text is shuffled afterwards.
    depths.sort_unstable_by(|a, b| b.cmp(a));
    let mut used: Vec<u8> = Vec::new();
    let mut picked: Vec<(usize, u8, u8)> = Vec::new();
    for &d0 in &depths {
      let mut d = d0;
      loop {
        let mut pick = None;
        for _ in 0..200 {
            let cands: Vec<usize> = (0..3).filter(|&c| lens[c] >= d).collect();
            let c = cands[r(rng, cands.len())];
            let i = r(rng, lens[c] - d + 1);
            let (src, ans) = (chains[c][i], chains[c][i + d]);
            if !used.contains(&ans) {
                pick = Some((src, ans));
                break;
            }
        }
        if let Some((src, ans)) = pick {
            used.push(ans);
            picked.push((d, src, ans));
            break;
        }
        assert!(!force_all && d > 1, "probe v2: no distinct answer at depth {d}");
        d -= 1;
      }
    }
    for i in (1..picked.len()).rev() {
        let j = r(rng, i + 1);
        picked.swap(i, j);
    }
    let mut queries = Vec::new();
    for (d, src, ans) in picked {
        let pos = bytes.len() + 1;
        bytes.extend_from_slice(&[b'0' + d as u8, src, ans]);
        queries.push((pos, d, ans));
    }
    while bytes.len() < 129 {
        bytes.push(b'.');
    }
    let toks: Vec<f32> = bytes[..128].iter().map(|&b| b as f32).collect();
    let tgts: Vec<f32> = bytes[1..129].iter().map(|&b| b as f32).collect();
    let mut mask = vec![0.0f32; 128];
    for &(pos, _, _) in &queries {
        mask[pos] = 1.0;
    }
    (toks, tgts, mask, queries)
}

/// One probe sample in the common form (toks, tgts, mask, [(pos, depth, ans)]) for v1 or v2.

/// Probe v3 (CP_PROBE_V=3, coordinator/Cam 2026-12-27): v2 over a SMALL alphabet so the rope TF's induction phase arrives early
/// (v2 over 52 letters needed ~5.5k steps for depth 1 alone). 18 letters (a..r, shuffled):
/// chain A of 13 edges (14 nodes) + chain B of 3 edges (4 nodes) = 16 shuffled `kv,` clauses (48 bytes) at bytes 30..78, so they
/// straddle the chunk-64 boundary; bytes 0..30 are '.'. Then 12 queries `D s a` (bytes 78..114), '.' padding to 129.
/// No structural shortcuts: a query's answer is never a chain sink (i + d < len), so "the node with no out-edge" never answers;
/// answers within a sample are distinct letters. Training d uniform 1..=CP_PROBE_MAXD (drops a hop if no distinct answer is
/// left); eval: one query of each depth 1..12 per sample.
fn gen_chain_v3(rng: &mut Rng, force_all: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, usize, u8)>) {
    let r = |rng: &mut Rng, n: usize| ((rng.next_u64() >> 20) as usize) % n;
    let mut alpha: Vec<u8> = (b'a'..=b'r').collect();
    for i in (1..alpha.len()).rev() {
        let j = r(rng, i + 1);
        alpha.swap(i, j);
    }
    let lens = [13usize, 3];
    let chains: Vec<Vec<u8>> = vec![alpha[0..14].to_vec(), alpha[14..18].to_vec()];
    let mut edges: Vec<(u8, u8)> = chains.iter().flat_map(|c| c.windows(2).map(|w| (w[0], w[1]))).collect();
    for i in (1..edges.len()).rev() {
        let j = r(rng, i + 1);
        edges.swap(i, j);
    }
    let mut bytes = vec![b'.'; 30];
    for (k, v) in &edges {
        bytes.extend_from_slice(&[*k, *v, b',']);
    }
    let mut depths: Vec<usize> = if force_all { (1..=12).collect() } else { (0..12).map(|_| 1 + r(rng, probe_maxd())).collect() };
    depths.sort_unstable_by(|a, b| b.cmp(a));
    let mut used: Vec<u8> = Vec::new();
    let mut picked: Vec<(usize, u8, u8)> = Vec::new();
    for &d0 in &depths {
        let mut d = d0;
        loop {
            // all (chain, start) with a non-sink answer at d hops and an unused answer
            let cands: Vec<(u8, u8)> = (0..2)
                .flat_map(|c| (0..lens[c]).filter(move |&i| i + d < lens[c]).map(move |i| (c, i)))
                .map(|(c, i)| (chains[c][i], chains[c][i + d]))
                .filter(|(_, a)| !used.contains(a))
                .collect();
            if !cands.is_empty() {
                let (src, ans) = cands[r(rng, cands.len())];
                used.push(ans);
                picked.push((d, src, ans));
                break;
            }
            assert!(!force_all && d > 1, "probe v3: no distinct answer at depth {d}");
            d -= 1;
        }
    }
    for i in (1..picked.len()).rev() {
        let j = r(rng, i + 1);
        picked.swap(i, j);
    }
    let mut queries = Vec::new();
    for (d, src, ans) in picked {
        let pos = bytes.len() + 1;
        bytes.extend_from_slice(&[b'0' + d as u8, src, ans]);
        queries.push((pos, d, ans));
    }
    assert_eq!(bytes.len(), 114);
    while bytes.len() < 129 {
        bytes.push(b'.');
    }
    let toks: Vec<f32> = bytes[..128].iter().map(|&b| b as f32).collect();
    let tgts: Vec<f32> = bytes[1..129].iter().map(|&b| b as f32).collect();
    let mut mask = vec![0.0f32; 128];
    for &(pos, _, _) in &queries {
        mask[pos] = 1.0;
    }
    (toks, tgts, mask, queries)
}

/// Diagnostic C (CP_PROBE_INCHUNK=1 with CP_PROBE_V=3): everything inside chunk 1 so CascadePtr's local rounds see all edges
/// (no reliance on the R memory slots). Bytes 0..64 '.'; one chain of 11 edges (12 of the 18 letters) as 11 shuffled `kv,`
/// clauses at 64..97; 8 queries `D s a` at 97..121 (d in 1..=8, answer never the sink, distinct answers); '.' to 129.
/// Eval: one query of each depth 1..8 per sample (depth buckets 9..12 are empty).
fn gen_chain_inchunk(rng: &mut Rng, force_all: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, usize, u8)>) {
    let r = |rng: &mut Rng, n: usize| ((rng.next_u64() >> 20) as usize) % n;
    let mut alpha: Vec<u8> = (b'a'..=b'r').collect();
    for i in (1..alpha.len()).rev() {
        let j = r(rng, i + 1);
        alpha.swap(i, j);
    }
    let len = 11usize;
    let chain: Vec<u8> = alpha[..len + 1].to_vec();
    let mut edges: Vec<(u8, u8)> = chain.windows(2).map(|w| (w[0], w[1])).collect();
    for i in (1..edges.len()).rev() {
        let j = r(rng, i + 1);
        edges.swap(i, j);
    }
    let mut bytes = vec![b'.'; 64];
    for (k, v) in &edges {
        bytes.extend_from_slice(&[*k, *v, b',']);
    }
    let maxd = probe_maxd().min(8);
    let mut depths: Vec<usize> = if force_all { (1..=8).collect() } else { (0..8).map(|_| 1 + r(rng, maxd)).collect() };
    depths.sort_unstable_by(|a, b| b.cmp(a));
    let mut used: Vec<u8> = Vec::new();
    let mut picked: Vec<(usize, u8, u8)> = Vec::new();
    for &d0 in &depths {
        let mut d = d0;
        loop {
            let cands: Vec<(u8, u8)> = (0..len)
                .filter(|&i| i + d < len)
                .map(|i| (chain[i], chain[i + d]))
                .filter(|(_, a)| !used.contains(a))
                .collect();
            if !cands.is_empty() {
                let (src, ans) = cands[r(rng, cands.len())];
                used.push(ans);
                picked.push((d, src, ans));
                break;
            }
            assert!(!force_all && d > 1, "probe inchunk: no distinct answer at depth {d}");
            d -= 1;
        }
    }
    for i in (1..picked.len()).rev() {
        let j = r(rng, i + 1);
        picked.swap(i, j);
    }
    let mut queries = Vec::new();
    for (d, src, ans) in picked {
        let pos = bytes.len() + 1;
        bytes.extend_from_slice(&[b'0' + d as u8, src, ans]);
        queries.push((pos, d, ans));
    }
    assert_eq!(bytes.len(), 121);
    while bytes.len() < 129 {
        bytes.push(b'.');
    }
    let toks: Vec<f32> = bytes[..128].iter().map(|&b| b as f32).collect();
    let tgts: Vec<f32> = bytes[1..129].iter().map(|&b| b as f32).collect();
    let mut mask = vec![0.0f32; 128];
    for &(pos, _, _) in &queries {
        mask[pos] = 1.0;
    }
    (toks, tgts, mask, queries)
}

fn gen_probe(rng: &mut Rng, ver: usize, eval_depth: Option<usize>) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(usize, usize, u8)>) {
    if ver == 3 && env_or("CP_PROBE_INCHUNK", 0usize) == 1 {
        return gen_chain_inchunk(rng, eval_depth.is_some());
    }
    if ver == 3 {
        return gen_chain_v3(rng, eval_depth.is_some());
    }
    if ver == 2 {
        return gen_chain_v2(rng, eval_depth.is_some());
    }
    let (x, y, m, d, pos, ans) = gen_byte_chain_sample(rng, eval_depth);
    (x, y, m, vec![(pos, d, ans)])
}

/// Probe model config. CP_PROBE_DIM=d (default 64 = ModelCfg::probe as-is): d_model = d, ff_rope = 2d, and for CascadePtr
/// arms ff_cp is chosen (multiples of 8) so the total param count is closest to the pure-rope arm at the same d.
fn probe_cfg(pure_rope: bool, k_rounds: usize) -> ModelCfg {
    let mut cfg = ModelCfg::probe(pure_rope, k_rounds);
    cfg.multi_sup = !pure_rope && env_or("CP_MULTI_SUP", 0usize) == 1;
    let d: usize = env_or("CP_PROBE_DIM", 64usize);
    if d == 64 {
        return cfg;
    }
    let count = |c: &ModelCfg| -> usize {
        let lm = lm_forward(c, 1, 128, 0);
        init_params(c, &lm.param_specs, 1).iter().map(|v| v.len()).sum()
    };
    cfg.d_model = d;
    cfg.ff_rope = 2 * d;
    cfg.ff_cp = 2 * d;
    if pure_rope {
        return cfg;
    }
    let mut rope = cfg.clone();
    rope.pure_rope = true;
    let target = count(&rope);
    let mut best = (usize::MAX, 8usize);
    for ff in (8..=2 * d).step_by(8) {
        cfg.ff_cp = ff;
        let diff = count(&cfg).abs_diff(target);
        if diff < best.0 {
            best = (diff, ff);
        }
    }
    cfg.ff_cp = best.1;
    cfg
}

fn run_byte_chain_probe(rt: &Runtime) -> Value {
    println!("\n=== [Check 4] Embedded Byte-Chain Depth Probe (2 disjoint chains, d1..d12 across chunk-64) ===");
    let steps: usize = env_or("CP_PROBE_STEPS", 1200);
    let batch: usize = env_or("CP_PROBE_BATCH", 32);
    let lr: f64 = env_or("CP_PROBE_LR", 0.003);
    let seed: u64 = env_or("CP_PROBE_SEED", 1);
    let eval_per_depth: usize = env_or("CP_PROBE_EVAL_PER_D", 64); // 12 * 64 = 768 test chains

    // Fixed held-out test set spanning d = 1..=12
    let mut eval_rng = Rng::new(99_001);
    let mut eval_samples = Vec::with_capacity(12 * eval_per_depth);
    let ver = env_or("CP_PROBE_V", 1usize);
    let curric: usize = env_or("CP_PROBE_CURRIC", 0usize);
    // CP_PROBE_GATE=thr (default 0 = off): loss-gated curriculum. Start at max depth 1; whenever the mean masked train loss
    // over the last 100 steps is < thr, unlock one more depth (and reset the window). Same rule for every arm.
    let gate: f64 = env_or("CP_PROBE_GATE", 0.0f64);
    // CP_PROBE_CONST_LR=1: constant lr after the 100-step warmup (no cosine decay), same for every arm.
    let const_lr = env_or("CP_PROBE_CONST_LR", 0usize) == 1;
    if ver >= 2 {
        println!("  probe v{ver}: dense 12-query chains (one query per depth 1..12 per eval sample)");
        for _ in 0..eval_per_depth {
            eval_samples.push(gen_probe(&mut eval_rng, ver, Some(0)));
        }
    } else {
        for d in 1..=12 {
            for _ in 0..eval_per_depth {
                eval_samples.push(gen_probe(&mut eval_rng, 1, Some(d)));
            }
        }
    }

    let arms: Vec<(&str, bool, usize)> = vec![
        ("rope_tf_4L", true, 1),
        ("cascade_ptr_K1", false, 1),
        ("cascade_ptr_K2", false, 2),
        ("cascade_ptr_K3", false, 3),
        ("cascade_ptr_K4", false, 4),
    ];
    // CP_PROBE_ARMS=rope_tf_4L,cascade_ptr_K4 runs only the listed arms (default: all 5)
    let arms: Vec<(&str, bool, usize)> = match std::env::var("CP_PROBE_ARMS") {
        Ok(list) => arms.into_iter().filter(|a| list.split(',').any(|x| x == a.0)).collect(),
        Err(_) => arms,
    };

    let mut results = Vec::new();
    let mut peak_vram_mib = 0u64;

    for (label, pure_rope, k_rounds) in arms {
        let cfg = probe_cfg(pure_rope, k_rounds);
        let step = lm_train(&cfg, batch, 128, 0.9, 0.999, 1e-8);
        let lm = &step.lm;
        let init = init_params(&cfg, &lm.param_specs, seed);
        let n_params: usize = init.iter().map(|v| v.len()).sum();
        let outs = step.outputs();
        let ins = inputs_of(&lm.graph, &weights_of(lm, &init));
        let (mut prog, couts) = compile(rt, &lm.graph, &outs, &lm.boundaries, &ins);

        let tok_i = prog.input(input_index(&lm.graph, lm.tokens));
        let tgt_i = prog.input(input_index(&lm.graph, lm.targets));
        let mask_i = prog.input(input_index(&lm.graph, lm.loss_mask.unwrap()));
        let hyp_i = prog.input(input_index(&lm.graph, step.hyper));
        let n = step.states.len();
        let swaps: Vec<(TensorId, TensorId)> = step
            .states
            .iter()
            .enumerate()
            .flat_map(|(i, s)| {
                [
                    (s.p, couts[2 + i]),
                    (s.m, couts[2 + n + i]),
                    (s.v, couts[2 + 2 * n + i]),
                ]
            })
            .map(|(src, new)| (prog.input(input_index(&lm.graph, src)), new))
            .collect();

        let mut rng = Rng::new(5000 + seed);
        let (mut x, mut y, mut m) = (
            vec![0.0f32; batch * 128],
            vec![0.0f32; batch * 128],
            vec![0.0f32; batch * 128],
        );
        let t0 = Instant::now();
        let warmup = 100usize;
        let mut last_loss = 0.0f64;
        let mut gate_maxd = 1usize;
        let mut gate_win: Vec<f64> = Vec::new();
        let mut unlock_steps: Vec<usize> = Vec::new();
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let warm = ((s + 1) as f64 / warmup as f64).min(1.0);
            let lr_t = if const_lr { lr * warm } else { lr * (0.05 + 0.95 * cos) * warm };
            let cur = if gate > 0.0 {
                gate_maxd
            } else if curric > 0 {
                1 + s / curric
            } else {
                12
            };
            PROBE_CUR_MAXD.store(cur, std::sync::atomic::Ordering::Relaxed);
            for bi in 0..batch {
                let (wx, wy, wm, _) = gen_probe(&mut rng, ver, None);
                x[bi * 128..(bi + 1) * 128].copy_from_slice(&wx);
                y[bi * 128..(bi + 1) * 128].copy_from_slice(&wy);
                m[bi * 128..(bi + 1) * 128].copy_from_slice(&wm);
            }
            prog.write(rt, tok_i, &x);
            prog.write(rt, tgt_i, &y);
            prog.write(rt, mask_i, &m);
            let t = s as i32 + 1;
            prog.write(
                rt,
                hyp_i,
                &[
                    (1.0 - 0.9f64.powi(t)) as f32,
                    (1.0 - 0.999f64.powi(t)) as f32,
                    lr_t as f32,
                ],
            );
            prog.run(rt);
            last_loss = prog.read(rt, couts[1])[0] as f64 / batch as f64;
            if gate > 0.0 && gate_maxd < (if env_or("CP_PROBE_INCHUNK", 0usize) == 1 { 8 } else { 12 }) {
                gate_win.push(last_loss);
                if gate_win.len() >= 100 {
                    let m = gate_win[gate_win.len() - 100..].iter().sum::<f64>() / 100.0;
                    if m < gate {
                        gate_maxd += 1;
                        unlock_steps.push(s + 1);
                        gate_win.clear();
                        println!("    {label} step {} unlock depth {gate_maxd} (mean loss {m:.3})", s + 1);
                    }
                }
            }
            if (s + 1) % 500 == 0 {
                println!("    {label} step {} loss {last_loss:.3} maxd {}", s + 1, probe_maxd());
            }
            for &(old, new) in &swaps {
                prog.swap(old, new);
            }
            if s == 20 {
                if let Some(vram) = query_self_vram_mib() {
                    peak_vram_mib = peak_vram_mib.max(vram);
                }
            }
        }
        rt.sync();
        let secs = t0.elapsed().as_secs_f64();
        let trained_params: Vec<Vec<f64>> = step
            .states
            .iter()
            .map(|s| to_f64(&prog.read(rt, prog.input(input_index(&lm.graph, s.p)))))
            .collect();
        drop(prog);

        // Evaluate exact top-1 accuracy on held-out d1..d12 primary cross-chunk queries
        let eval_b = 32usize;
        let lm_e = lm_forward(&cfg, eval_b, 128, 0);
        let ins_e = inputs_of(&lm_e.graph, &weights_of(&lm_e, &trained_params));
        let (prog_e, couts_e) = compile(rt, &lm_e.graph, &[lm_e.logits], &lm_e.boundaries, &ins_e);
        let etok = prog_e.input(input_index(&lm_e.graph, lm_e.tokens));
        let mut correct_by_d = vec![0usize; 12];
        let mut total_by_d = vec![0usize; 12];
        for chunk in eval_samples.chunks(eval_b) {
            let mut ex = vec![0.0f32; eval_b * 128];
            for (bi, (wx, _, _, _)) in chunk.iter().enumerate() {
                ex[bi * 128..(bi + 1) * 128].copy_from_slice(wx);
            }
            prog_e.write(rt, etok, &ex);
            prog_e.run(rt);
            let logits = prog_e.read(rt, couts_e[0]);
            for (bi, (_, _, _, qs)) in chunk.iter().enumerate() {
              for (qpos, depth, ans) in qs {
                let off = (bi * 128 + *qpos) * cfg.vocab;
                let slice = &logits[off..off + cfg.vocab];
                let mut best_v = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for (v, &sc) in slice.iter().enumerate() {
                    if sc > best_s {
                        best_s = sc;
                        best_v = v;
                    }
                }
                total_by_d[*depth - 1] += 1;
                if best_v == *ans as usize {
                    correct_by_d[*depth - 1] += 1;
                }
              }
            }
        }
        drop(prog_e);

        let acc_by_d: Vec<f64> = (0..12)
            .map(|i| correct_by_d[i] as f64 / total_by_d[i].max(1) as f64)
            .collect();
        let mean_slice = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
        let acc_all = mean_slice(&acc_by_d);
        let acc_1_4 = mean_slice(&acc_by_d[0..4]);
        let acc_5_8 = mean_slice(&acc_by_d[4..8]);
        let acc_9_12 = mean_slice(&acc_by_d[8..12]);
        println!(
            "  {label:<16} params={n_params:<7} ({secs:.1}s, loss={last_loss:.3}) | all={acc_all:.3} | d1-4={acc_1_4:.3} | d5-8={acc_5_8:.3} | d9-12={acc_9_12:.3}"
        );
        results.push(json!({
            "arm": label,
            "pure_rope": pure_rope,
            "k_rounds": k_rounds,
            "params": n_params,
            "steps": steps,
            "train_seconds": secs,
            "final_train_loss": last_loss,
            "acc_all": acc_all,
            "acc_d1_4": acc_1_4,
            "acc_d5_8": acc_5_8,
            "acc_d9_12": acc_9_12,
            "acc_by_depth": acc_by_d,
            "d_model": cfg.d_model,
            "ff_cp": cfg.ff_cp,
            "gate_final_maxd": if gate > 0.0 { gate_maxd } else { 0 },
            "gate_unlock_steps": unlock_steps,
        }));
    }

    println!("  Probe peak GPU VRAM (self PID): {peak_vram_mib} MiB (limit <= 1228 MiB)");
    json!({
        "passed": peak_vram_mib <= 1228,
        "probe_version": ver,
        "curriculum_steps_per_depth": curric,
        "curriculum_gate_loss": gate,
        "const_lr": const_lr,
        "probe_dim": env_or("CP_PROBE_DIM", 64usize),
        "inchunk": env_or("CP_PROBE_INCHUNK", 0usize),
        "multi_sup_probe": env_or("CP_MULTI_SUP", 0usize),
        "train_maxd": env_or("CP_PROBE_MAXD", 12usize),
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "seed": seed,
        "eval_per_depth": eval_per_depth,
        "peak_vram_mib": peak_vram_mib,
        "arms": results,
    })
}

fn run_selftest(out_path: &str) {
    let rt = cuda();
    let c3 = check_param_budget();
    let c1 = check_causality(&rt);
    let c2 = check_parity_and_grads(&rt);
    if std::env::var("CP_SKIP_PROBE").as_deref() == Ok("1") {
        println!("\n(CP_SKIP_PROBE=1: skipping Check 4)");
        return;
    }
    let c4 = run_byte_chain_probe(&rt);

    let all_passed = c1["passed"].as_bool().unwrap_or(false)
        && c2["passed"].as_bool().unwrap_or(false)
        && c3["passed"].as_bool().unwrap_or(false)
        && c4["passed"].as_bool().unwrap_or(false);

    let report = json!({
        "all_passed": all_passed,
        "check1_causality": c1,
        "check2_parity_and_grad": c2,
        "check3_param_budget": c3,
        "check4_byte_chain_probe": c4,
    });
    if let Some(parent) = std::path::Path::new(out_path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(out_path, serde_json::to_string_pretty(&report).unwrap() + "\n").unwrap();
    println!("\nWrote {out_path} (all_passed = {all_passed})");
}

// ─── Phase 2: Full enwik8 Training & Streaming Evaluation (128 / 512 / 2048) ─

fn lm_window(data: &[u8], rng: &mut Rng, ctx: usize) -> (Vec<f32>, Vec<f32>) {
    let start = ((rng.next_u64() >> 20) as usize) % (data.len() - ctx - 1);
    let tok = |b: &u8| *b as f32;
    (
        data[start..start + ctx].iter().map(tok).collect(),
        data[start + 1..start + ctx + 1].iter().map(tok).collect(),
    )
}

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

/// Evaluate tiles of arbitrary length (`128`, `512`, `2048`, ...) using `lm_forward_stream`
/// (exact 128-token sliding RoPE on layers 0,1,3 + persistent chunkwise-64 3-bank Bierman carry on layer 2).
fn eval_tiles_stream(
    rt: &Runtime,
    cfg: &ModelCfg,
    params: &[Vec<f64>],
    windows: &[(Vec<f32>, Vec<f32>)],
    batch: usize,
    win_len: usize,
    carry_mem: bool,
) -> Vec<Vec<f32>> {
    let seq = windows[0].0.len();
    let bc = cfg.chunk_size;
    assert!(seq % bc == 0);
    let n_chunks = seq / bc;
    let b = batch.min(windows.len()).max(1);

    let sg = lm_forward_stream(cfg, b, win_len);
    let mut outs = vec![sg.nll];
    for &(_, _, ko, vo) in &sg.kv_caches {
        outs.push(ko);
        outs.push(vo);
    }
    if let Some(mo) = sg.mem_out {
        outs.extend(mo);
    }
    let ins = inputs_of(&sg.graph, &stream_weights_of(&sg, params));
    let (mut prog, couts) = compile(rt, &sg.graph, &outs, &sg.boundaries, &ins);

    let tok_i = prog.input(input_index(&sg.graph, sg.tokens));
    let tgt_i = prog.input(input_index(&sg.graph, sg.targets));
    let vl_i = prog.input(input_index(&sg.graph, sg.valid_len));
    let ma_i = prog.input(input_index(&sg.graph, sg.mem_active));

    let mut kv_ids = Vec::new();
    let mut idx = 1usize;
    for &(ki, vi, _, _) in &sg.kv_caches {
        let ki_id = prog.input(input_index(&sg.graph, ki));
        let vi_id = prog.input(input_index(&sg.graph, vi));
        kv_ids.push((ki_id, couts[idx], vi_id, couts[idx + 1]));
        idx += 2;
    }
    let mut mem_ids = Vec::new();
    if let Some(mi) = sg.mem_in {
        for j in 0..4 {
            mem_ids.push((prog.input(input_index(&sg.graph, mi[j])), couts[idx + j]));
        }
    }

    let zero_kv = vec![0.0f32; b * win_len * cfg.d_model];
    let zero_w = vec![0.0f32; b * cfg.d_v * cfg.d_k];
    let eye_q = init_q_prec_f32(b, cfg.blk());

    let mut all_nll = Vec::with_capacity(windows.len());
    for batch_win in windows.chunks(b) {
        let cur_b = batch_win.len();
        // Reset KV caches and 3-bank Bierman state at tile start
        for &(ki, _, vi, _) in &kv_ids {
            prog.write(rt, ki, &zero_kv);
            prog.write(rt, vi, &zero_kv);
        }
        if !mem_ids.is_empty() {
            prog.write(rt, mem_ids[0].0, &zero_w);
            prog.write(rt, mem_ids[1].0, &zero_w);
            prog.write(rt, mem_ids[2].0, &zero_w);
            prog.write(rt, mem_ids[3].0, &eye_q);
        }

        let mut tile_nll: Vec<Vec<f32>> = vec![Vec::with_capacity(seq); cur_b];
        let mut x = vec![0.0f32; b * bc];
        let mut y = vec![0.0f32; b * bc];

        for c in 0..n_chunks {
            x.fill(0.0);
            y.fill(0.0);
            for (bi, (wx, wy)) in batch_win.iter().enumerate() {
                x[bi * bc..(bi + 1) * bc].copy_from_slice(&wx[c * bc..(c + 1) * bc]);
                y[bi * bc..(bi + 1) * bc].copy_from_slice(&wy[c * bc..(c + 1) * bc]);
            }
            let valid = ((c * bc).min(win_len)) as f32;
            let active = if c > 0 && carry_mem { 1.0f32 } else { 0.0f32 };
            prog.write(rt, tok_i, &x);
            prog.write(rt, tgt_i, &y);
            prog.write(rt, vl_i, &[valid]);
            prog.write(rt, ma_i, &[active]);
            prog.run(rt);
            let nll_c = prog.read(rt, couts[0]);
            for bi in 0..cur_b {
                tile_nll[bi].extend_from_slice(&nll_c[bi * bc..(bi + 1) * bc]);
            }
            for &(ki, ko, vi, vo) in &kv_ids {
                prog.swap(ki, ko);
                prog.swap(vi, vo);
            }
            if carry_mem {
                for &(mi, mo) in &mem_ids {
                    prog.swap(mi, mo);
                }
            }
        }
        all_nll.extend(tile_nll);
    }
    all_nll
}

fn score_split_stream(
    rt: &Runtime,
    cfg: &ModelCfg,
    params: &[Vec<f64>],
    name: &str,
    data: &[u8],
    bytes: usize,
    ctx: usize,
) -> Vec<(String, f64)> {
    let bits = |v: f64| v / std::f64::consts::LN_2;
    let eval_batch: usize = env_or("LM_EVAL_BATCH", 64);
    let mut out = Vec::new();

    for &(mult, label) in &[(1usize, ""), (4, "_x4"), (16, "_x16")] {
        let len = mult * ctx;
        let wins = tiles(data, bytes, len);
        if wins.is_empty() {
            continue;
        }
        let nll = eval_tiles_stream(rt, cfg, params, &wins, eval_batch, ctx, true);
        let n = nll.len() as f64;
        let all = nll
            .iter()
            .map(|w| w.iter().map(|&v| v as f64).sum::<f64>() / w.len() as f64)
            .sum::<f64>()
            / n;
        out.push((format!("{name}{label}_bpc"), bits(all)));
        if mult > 1 {
            let beyond = nll
                .iter()
                .map(|w| w[ctx..].iter().map(|&v| v as f64).sum::<f64>() / (w.len() - ctx) as f64)
                .sum::<f64>()
                / n;
            out.push((format!("{name}{label}_beyond_bpc"), bits(beyond)));
        }
        println!(
            "  eval {name} len={len} ({} tiles): bpc={:.4}{}",
            wins.len(),
            bits(all),
            if mult > 1 {
                format!(" beyond128={:.4}", out.last().unwrap().1)
            } else {
                String::new()
            }
        );
    }
    out
}

fn train_enwik8() {
    let corpus_path = std::env::var("LM_CORPUS")
        .unwrap_or_else(|_| "/mnt/data/scratch/text/enwik8/enwik8".into());
    let corpus = std::fs::read(&corpus_path).expect("read enwik8 corpus");
    let (a, b) = if corpus.len() == 100_000_000 {
        (90_000_000, 95_000_000)
    } else {
        (corpus.len() * 90 / 100, corpus.len() * 95 / 100)
    };
    let (train, val, test) = (&corpus[..a], &corpus[a..b], &corpus[b..]);

    let tag = std::env::var("LM_TAG").unwrap_or_else(|_| "cp".into());
    let steps: usize = env_or("LM_STEPS", 20_000);
    let batch: usize = env_or("LM_BATCH", 16);
    let ctx: usize = env_or("LM_CTX", 128);
    let lr: f64 = env_or("LM_LR", 0.001);
    let seed: u64 = env_or("LM_SEED", 1);
    let log: usize = env_or("LM_LOG", 1000);
    let warmup: usize = env_or("LM_WARMUP", 500);
    let k_rounds: usize = env_or("CP_K", 4);
    let multi_sup: bool = env_or("CP_MULTI_SUP", 0usize) != 0; // Fix B: default off (was on)
    let val_bytes: usize = env_or("LM_VAL_BYTES", 1_000_000);
    let test_bytes: usize = env_or("LM_TEST_BYTES", 5_000_000);
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let mut cfg = ModelCfg::full_enwik8(k_rounds);
    cfg.multi_sup = multi_sup;
    // CP_PURE_ROPE=1: layer 2 is a plain RoPE block too (sanity check of this file's transformer vs text_lm's)
    if env_or("CP_PURE_ROPE", 0usize) == 1 {
        cfg.pure_rope = true;
        cfg.multi_sup = false;
    }

    let rt = cuda();
    let step = lm_train(&cfg, batch, ctx, beta1, beta2, 1e-8);
    let lm = &step.lm;
    let init = init_params(&cfg, &lm.param_specs, seed);
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("cascade_ptr K={k_rounds} multi_sup={multi_sup} params={n_params} lr={lr} seed={seed} steps={steps}");
    if std::env::var("LM_COUNT").is_ok() {
        return;
    }

    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, hyper) = (
        input(&prog, lm.tokens),
        input(&prog, lm.targets),
        input(&prog, step.hyper),
    );
    let n = step.states.len();
    let swaps: Vec<(TensorId, TensorId)> = step
        .states
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            [
                (s.p, couts[2 + i]),
                (s.m, couts[2 + n + i]),
                (s.v, couts[2 + 2 * n + i]),
            ]
        })
        .map(|(src, new)| (input(&prog, src), new))
        .collect();

    // Match text_lm's exact RNG stream (Rng::new(900 + seed), 2 draws per sample)
    let mut rng = Rng::new(900 + seed);
    let t0 = Instant::now();
    let mut running_final = 0.0f64;
    let mut running_total = 0.0f64;
    let mut peak_vram_mib = 0u64;
    let (mut x, mut y) = (vec![0.0f32; batch * ctx], vec![0.0f32; batch * ctx]);

    for s in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let warm = if warmup > 0 {
            ((s + 1) as f64 / warmup as f64).min(1.0)
        } else {
            1.0
        };
        let lr_t = lr * (0.05 + 0.95 * cos) * warm;
        for bi in 0..batch {
            let (wx, wy) = lm_window(train, &mut rng, ctx);
            let _ = rng.next_u64(); // match text_lm's second RNG draw per sample
            x[bi * ctx..(bi + 1) * ctx].copy_from_slice(&wx);
            y[bi * ctx..(bi + 1) * ctx].copy_from_slice(&wy);
        }
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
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
        running_total += prog.read(&rt, couts[0])[0] as f64 / batch as f64;
        running_final += prog.read(&rt, couts[1])[0] as f64 / batch as f64;
        for &(old, new) in &swaps {
            prog.swap(old, new);
        }
        if s == 20 || (s + 1) % log == 0 {
            if let Some(vram) = query_self_vram_mib() {
                peak_vram_mib = peak_vram_mib.max(vram);
            }
        }
        if (s + 1) % log == 0 {
            println!(
                "step {} train_bpc {:.3} (sup_bpc {:.3}) vram={}MiB elapsed {:.0}s",
                s + 1,
                running_final / log as f64 / std::f64::consts::LN_2,
                running_total / log as f64 / std::f64::consts::LN_2,
                peak_vram_mib,
                t0.elapsed().as_secs_f64()
            );
            running_final = 0.0;
            running_total = 0.0;
        }
    }
    rt.sync();
    let train_seconds = t0.elapsed().as_secs_f64();
    let steps_per_second = steps as f64 / train_seconds;
    let tok_per_second = steps_per_second * (batch * ctx) as f64;
    println!(
        "trained {steps} steps in {train_seconds:.1}s: {steps_per_second:.2} steps/s ({tok_per_second:.0} tok/s), peak_vram={peak_vram_mib} MiB"
    );

    let params: Vec<Vec<f64>> = step
        .states
        .iter()
        .map(|s| to_f64(&prog.read(&rt, input(&prog, s.p))))
        .collect();
    drop(prog);

    if let Ok(save_path) = std::env::var("CP_SAVE") {
        let bytes: Vec<u8> = params
            .iter()
            .flatten()
            .flat_map(|v| (*v as f32).to_le_bytes())
            .collect();
        std::fs::write(&save_path, bytes).unwrap();
    }

    let t_eval = Instant::now();
    let mut evals = Vec::new();
    if val_bytes > 0 {
        evals.extend(score_split_stream(&rt, &cfg, &params, "val", val, val_bytes, ctx));
    }
    if test_bytes > 0 {
        evals.extend(score_split_stream(&rt, &cfg, &params, "test", test, test_bytes, ctx));
    }
    let eval_seconds = t_eval.elapsed().as_secs_f64();

    let mut obj = serde_json::Map::new();
    obj.insert("model".into(), json!(if cfg.pure_rope { "cp_pure_rope" } else { "cascade_ptr" }));
    obj.insert("tag".into(), json!(tag));
    obj.insert("dim".into(), json!(cfg.d_model));
    obj.insert("layers".into(), json!(cfg.layers));
    obj.insert("cp_layer".into(), json!(cfg.cp_layer));
    obj.insert("heads".into(), json!(cfg.heads));
    obj.insert("k_rounds".into(), json!(cfg.k_rounds));
    obj.insert("multi_sup".into(), json!(cfg.multi_sup));
    obj.insert("rope_base".into(), json!(cfg.rope_base));
    obj.insert("final_norm".into(), json!(1));
    obj.insert("params".into(), json!(n_params));
    obj.insert("seed".into(), json!(seed));
    obj.insert("lr".into(), json!(lr));
    obj.insert("steps".into(), json!(steps));
    obj.insert("batch".into(), json!(batch));
    obj.insert("ctx".into(), json!(ctx));
    obj.insert("val_bytes".into(), json!(val_bytes));
    obj.insert("test_bytes".into(), json!(test_bytes));
    obj.insert("train_seconds".into(), json!(train_seconds));
    obj.insert("steps_per_second".into(), json!(steps_per_second));
    obj.insert("tok_per_second".into(), json!(tok_per_second));
    obj.insert("peak_vram_mib".into(), json!(peak_vram_mib));
    obj.insert("eval_seconds".into(), json!(eval_seconds));
    for (k, v) in evals {
        obj.insert(k, json!(v));
    }
    let row = serde_json::to_string(&Value::Object(obj)).unwrap();
    println!("{row}");
    let out_dir = std::env::var("LM_OUT")
        .unwrap_or_else(|_| "/tmp/opencode/threads3/cascade_ptr".into());
    let _ = std::fs::create_dir_all(&out_dir);
    let out_file = format!("{out_dir}/cp_{tag}_s{seed}.json");
    std::fs::write(&out_file, row + "\n").unwrap();
    println!("wrote {out_file}");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("selftest") => {
            let out = args
                .get(2)
                .map(|s| s.as_str())
                .unwrap_or("/tmp/opencode/threads3/cascade_ptr/selftest.json");
            run_selftest(out);
        }
        Some("probe") => {
            let rt = cuda();
            let res = run_byte_chain_probe(&rt);
            let out = args
                .get(2)
                .map(|s| s.as_str())
                .unwrap_or("/tmp/opencode/threads3/cascade_ptr/probe.json");
            std::fs::write(out, serde_json::to_string_pretty(&res).unwrap() + "\n").unwrap();
            println!("wrote {out}");
        }
        Some("train") | None => train_enwik8(),
        Some(other) => {
            eprintln!("unknown subcommand '{other}' (expected selftest | probe | train)");
            std::process::exit(1);
        }
    }
}
