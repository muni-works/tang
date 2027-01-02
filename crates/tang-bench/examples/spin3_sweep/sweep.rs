//! `PZ_LIFT=1`: several puzzle runs (own weights, seed, learning rate, data
//! order, optimizer state) trained as one program through the run axis of
//! [`lift_runs`](crate::lift::lift_runs).
//!
//! Runs: every `PZ_LRS` (default `PZ_LR`) x every `PZ_SEEDS`, learning rate
//! outermost. Run `r` draws its batches from its own generator in the order
//! the single-run harness does, so it sees the data of `PZ_SEEDS=<seed>`
//! alone. One `pz_<task>_<tag>_lr<lr>_<seed>.json` per run plus
//! `sweep_<task>_<tag>.json` with the timing of the whole program.
use super::*;
use crate::lift::{lift_runs, run_slice};

fn list<T: std::str::FromStr>(key: &str) -> Option<Vec<T>> {
    let v = std::env::var(key).ok()?;
    Some(v.split(',').filter_map(|s| s.trim().parse().ok()).collect())
}

pub fn run_lifted(c: &Pz) {
    let c = c.clone();
    let tag = std::env::var("PZ_TAG").unwrap_or_else(|_| "x".into());
    let steps: usize = env_or("PZ_STEPS", 2000);
    let batch: usize = env_or("PZ_BATCH", 64);
    let warm: usize = env_or("PZ_WARMUP", 200);
    let aug = env_or("PZ_AUG", 1) == 1;
    let evals: usize = env_or("PZ_EVALS", 5);
    let rlist: Vec<usize> = list("PZ_REVAL").unwrap_or_else(|| vec![1, 2, 4, 8, 16, 32]);
    let (beta1, beta2) = (0.9f64, env_or("PZ_BETA2", 0.999f64));
    let (t, d) = (c.t(), c.dim);
    let lrs: Vec<f64> = list("PZ_LRS").unwrap_or_else(|| vec![env_or("PZ_LR", 0.001)]);
    let seeds: Vec<u64> = list("PZ_SEEDS").unwrap_or_else(|| vec![1]);
    // (lr, seed) of every run
    let runs: Vec<(f64, u64)> = lrs.iter().flat_map(|&lr| seeds.iter().map(move |&s| (lr, s))).collect();
    let nr = runs.len();
    // PZ_SYNC=1: wait for the GPU after every step, so the host-side split below is exact
    let sync_each = env_or("PZ_SYNC", 0) == 1;

    let (train, val, test) = make_sets(&c);
    let inits: Vec<Vec<Vec<f64>>> = runs.iter().map(|&(_, s)| c.init(s)).collect();
    let n_params: usize = inits[0].iter().map(|p| p.len()).sum();
    println!(
        "task {} model {} dim {} layers {} rounds {} segs {} rand {} params {n_params}; {nr} runs in one program: {:?}",
        c.task,
        if c.spin { "spin" } else { "rope" },
        d,
        c.layers,
        c.rounds,
        c.segs,
        c.rand,
        runs
    );
    let rt = cuda();
    let step = pz_train(&c, batch, beta1, beta2);
    let f = &step.f;
    let mut outs = vec![f.loss, f.state_out];
    outs.extend(step.states.iter().map(|s| s.p2));
    outs.extend(step.states.iter().map(|s| s.m2));
    outs.extend(step.states.iter().map(|s| s.v2));
    outs.extend(step.emas.iter().map(|e| e.1));

    // the run axis: everything per run except the position tables and the loss mask
    let t_lift = Instant::now();
    let shared = [f.pos[0], f.pos[1], f.pos[2], f.mask];
    let lf = lift_runs(&f.g, nr, &shared);
    let louts: Vec<TensorId> = outs.iter().map(|&o| lf.at(o)).collect();
    let lbounds: Vec<TensorId> = f.boundaries.iter().map(|&o| lf.at(o)).collect();
    let per_run: Vec<Vec<Vec<f64>>> = inits.iter().map(|p| inputs(&f.g, &base_set(&c, f, batch, p))).collect();
    let mut lins: Vec<Vec<f64>> = vec![Vec::new(); per_run[0].len()];
    for (i, node) in f.g.nodes().iter().enumerate() {
        if let Op::Input(k) = node.op {
            lins[k] = if lf.per_run(TensorId::from_index(i)) {
                per_run.iter().flat_map(|ins| ins[k].iter().copied()).collect()
            } else {
                per_run[0][k].clone()
            };
        }
    }
    println!(
        "lifted {} nodes -> {} nodes in {:.2}s",
        f.g.nodes().len(),
        lf.g.nodes().len(),
        t_lift.elapsed().as_secs_f64()
    );
    if env_or("PZ_PROFILE", 0) == 1 {
        return profile(&rt, &c, &lf.g, &louts, &lbounds, &lins, nr, &tag);
    }
    let t_compile = Instant::now();
    let (mut prog, couts) = compile(&rt, &lf.g, &louts, &lbounds, &lins);
    let compile_secs = t_compile.elapsed().as_secs_f64();
    let input = |p: &Program, x: TensorId| p.input(input_index(&f.g, x));
    let (tok, tgt, st, hyper) = (input(&prog, f.tokens), input(&prog, f.targets), input(&prog, f.state_in), input(&prog, step.hyper));
    let cnt = f.count.map(|x| input(&prog, x));
    let kcnt = f.kcount.map(|x| input(&prog, x));
    let n = step.states.len();
    let mut swaps: Vec<(TensorId, TensorId)> = Vec::new();
    for (i, s) in step.states.iter().enumerate() {
        swaps.push((input(&prog, s.p), couts[2 + i]));
        swaps.push((input(&prog, s.m), couts[2 + n + i]));
        swaps.push((input(&prog, s.v), couts[2 + 2 * n + i]));
    }
    for (i, e) in step.emas.iter().enumerate() {
        swaps.push((input(&prog, e.0), couts[2 + 3 * n + i]));
    }
    // evaluation: the single-run forward program, one run after another
    let eb: usize = env_or("PZ_EVAL_BATCH", 128);
    let mut ev = Evaler::new(&rt, &c, &inits[0], eb);
    // weights of run `r` (its moving average when PZ_EMA is on)
    let read_params = |prog: &Program, rt: &Runtime| -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| match step.emas.get(i) {
                Some(e) => prog.read(rt, input(prog, e.0)),
                None => prog.read(rt, input(prog, step.states[i].p)),
            })
            .collect()
    };
    let of_run = |all: &[Vec<f32>], r: usize| -> Vec<Vec<f32>> { all.iter().map(|w| run_slice(w, nr, r).to_vec()).collect() };

    let mut rngs: Vec<Rng> = runs.iter().map(|&(_, s)| Rng::new(900 + s)).collect();
    let bt = batch * t;
    let (mut x, mut y) = (vec![0.0f32; nr * bt], vec![0.0f32; nr * bt]);
    let zero_state = vec![0.0f32; nr * bt * d];
    let mut kbuf = vec![0.0f32; nr * batch];
    let mut hbuf = vec![0.0f32; nr * 3];
    let mut running = vec![(0.0f64, 0.0f64); nr];
    let mut curves: Vec<Vec<String>> = vec![Vec::new(); nr];
    // every 10th step's loss of every run: the curve the correctness check compares
    let mut losses: Vec<Vec<f32>> = vec![Vec::new(); nr];
    let log = (steps / evals).max(1);
    let mut s = 0usize;
    let mut eval_time = 0.0f64;
    // host-side split of the training loop (seconds)
    let (mut t_data, mut t_write, mut t_run, mut t_read) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let t0 = Instant::now();
    while s < steps {
        let td = Instant::now();
        for (r, rng) in rngs.iter_mut().enumerate() {
            for bi in 0..batch {
                let p = &train[rnd(rng, train.len())];
                let p = match (aug, c.geo) {
                    (false, _) => p.clone(),
                    (true, Some(geo)) => sudoku_aug(geo, rng, p),
                    (true, None) => maze_aug(c.side, rng, p),
                };
                let at = (r * batch + bi) * t;
                for j in 0..t {
                    x[at + j] = p.x[j] as f32;
                    y[at + j] = p.y[j] as f32;
                }
            }
        }
        t_data += td.elapsed().as_secs_f64();
        let tw = Instant::now();
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
        prog.write(&rt, st, &zero_state);
        t_write += tw.elapsed().as_secs_f64();
        for seg in 0..c.segs {
            if s >= steps {
                break;
            }
            let tw = Instant::now();
            if let Some(kc) = kcnt {
                for (r, rng) in rngs.iter_mut().enumerate() {
                    for b in 0..batch {
                        kbuf[r * batch + b] = 1.0 + rnd(rng, c.passes) as f32;
                    }
                }
                prog.write(&rt, kc, &kbuf);
            }
            if let Some(cnt) = cnt {
                for (r, rng) in rngs.iter_mut().enumerate() {
                    for b in 0..batch {
                        kbuf[r * batch + b] = 1.0 + rnd(rng, c.rounds) as f32;
                    }
                }
                prog.write(&rt, cnt, &kbuf);
            }
            let w = ((s + 1) as f64 / warm as f64).min(1.0);
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let ti = s as i32 + 1;
            for (r, &(lr, _)) in runs.iter().enumerate() {
                let lr_t = lr * w * (0.05 + 0.95 * cos);
                hbuf[r * 3] = (1.0 - beta1.powi(ti)) as f32;
                hbuf[r * 3 + 1] = (1.0 - beta2.powi(ti)) as f32;
                hbuf[r * 3 + 2] = lr_t as f32;
            }
            prog.write(&rt, hyper, &hbuf);
            t_write += tw.elapsed().as_secs_f64();
            let tr = Instant::now();
            prog.run(&rt);
            if sync_each {
                rt.sync();
            }
            t_run += tr.elapsed().as_secs_f64();
            if (s + 1) % 10 == 0 {
                let tr = Instant::now();
                let l = prog.read(&rt, couts[0]);
                t_read += tr.elapsed().as_secs_f64();
                for r in 0..nr {
                    losses[r].push(l[r]);
                    if seg + 1 == c.segs || c.segs == 1 {
                        running[r].0 += l[r] as f64;
                        running[r].1 += 1.0;
                    }
                }
            }
            for &(old, new) in &swaps {
                prog.swap(old, new);
            }
            prog.swap(st, couts[1]);
            s += 1;
            if s % log == 0 && s < steps {
                let te = Instant::now();
                let all = read_params(&prog, &rt);
                for r in 0..nr {
                    ev.load(&rt, &of_run(&all, r));
                    let tl = ev.score(&rt, &c, &val, &rlist);
                    let line: Vec<String> = rlist
                        .iter()
                        .enumerate()
                        .map(|(i, q)| format!("R{q} {:.3}/{:.3}", tl[i][0][0] / tl[i][0][1], tl[i][0][2] / tl[i][0][3]))
                        .collect();
                    println!(
                        "run {r} lr {} seed {} step {s} train_loss(last seg) {:.4} val cell/exact {} elapsed {:.0}s",
                        runs[r].0,
                        runs[r].1,
                        running[r].0 / running[r].1.max(1.0),
                        line.join(" "),
                        t0.elapsed().as_secs_f64()
                    );
                    curves[r].push(format!("{{\"step\": {s}, \"val\": {}}}", fmt_tally(&c, &rlist, &tl)));
                    running[r] = (0.0, 0.0);
                }
                eval_time += te.elapsed().as_secs_f64();
            }
        }
    }
    rt.sync();
    let secs = t0.elapsed().as_secs_f64() - eval_time;
    let sps = steps as f64 / secs;
    println!(
        "{nr} runs x {steps} steps in {secs:.1}s: {sps:.2} steps/s of the program, {:.2} run-steps/s; host split: data {t_data:.1}s write {t_write:.1}s run {t_run:.1}s read {t_read:.1}s; compile {compile_secs:.1}s",
        sps * nr as f64
    );
    let te = Instant::now();
    let all = read_params(&prog, &rt);
    for r in 0..nr {
        let (lr, seed) = runs[r];
        ev.load(&rt, &of_run(&all, r));
        let tv = ev.score(&rt, &c, &val, &rlist);
        let tt = ev.score(&rt, &c, &test, &rlist);
        let line: Vec<String> = rlist
            .iter()
            .enumerate()
            .map(|(i, q)| format!("R{q} {:.3}/{:.3}", tt[i][0][0] / tt[i][0][1], tt[i][0][2] / tt[i][0][3]))
            .collect();
        println!("run {r} lr {lr} seed {seed} FINAL test cell/exact {}", line.join(" "));
        let curve10: Vec<String> = losses[r].iter().map(|v| format!("{v:.6}")).collect();
        let row = Row {
            tag: &format!("{tag}_lr{lr}"),
            lr,
            steps,
            batch,
            train_n: train.len(),
            aug,
            n_params,
            seed,
            train_loss: running[r].0 / running[r].1.max(1.0),
            sps,
            secs,
            val: fmt_tally(&c, &rlist, &tv),
            test: fmt_tally(&c, &rlist, &tt),
            by_k: String::new(),
            curve: curves[r].join(", "),
            extra: format!(
                ", \"runs_in_program\": {nr}, \"run_index\": {r}, \"run_steps_per_second\": {:.1}, \"loss_every_10\": [{}]",
                sps * nr as f64,
                curve10.join(", ")
            ),
        }
        .json(&c);
        std::fs::write(format!("{}/pz_{}_{tag}_lr{lr}_{seed}.json", out_dir(), c.task), &row).unwrap();
    }
    let final_eval = te.elapsed().as_secs_f64();
    let timing = format!(
        "{{\"task\": \"{}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"params\": {n_params}, \"runs\": {nr}, \"steps\": {steps}, \"batch\": {batch}, \"rounds\": {}, \"segs\": {}, \"train_seconds\": {secs:.2}, \"steps_per_second\": {sps:.3}, \"run_steps_per_second\": {:.3}, \"host_data_seconds\": {t_data:.2}, \"host_write_seconds\": {t_write:.2}, \"host_run_seconds\": {t_run:.2}, \"host_read_seconds\": {t_read:.2}, \"sync_each_step\": {sync_each}, \"compile_seconds\": {compile_secs:.1}, \"mid_eval_seconds\": {eval_time:.1}, \"final_eval_seconds\": {final_eval:.1}}}\n",
        c.task,
        if c.spin { "spin" } else { "rope" },
        c.rounds,
        c.segs,
        sps * nr as f64
    );
    std::fs::write(format!("{}/sweep_{}_{tag}.json", out_dir(), c.task), timing).unwrap();
}

/// `PZ_PROFILE=1`: the training step kernel by kernel. Each kernel's time is
/// the minimum over single launches bracketed by GPU events
/// (`Program::time_kernel`), so another tenant's time slice rarely lands in
/// it; the whole step is the minimum over batches of runs (`Program::time`).
/// The inputs are the initial weights and zero data: kernel times do not
/// depend on the values. Writes `prof_<task>_<tag>.json`.
#[allow(clippy::too_many_arguments)]
fn profile(
    rt: &Runtime,
    c: &Pz,
    g: &TensorGraph,
    outs: &[TensorId],
    barriers: &[TensorId],
    ins: &[Vec<f64>],
    nr: usize,
    tag: &str,
) {
    let (cg, couts) = crate::opt::compile_passes(g, outs, barriers);
    let ins32 = to_f32(ins);
    let refs: Vec<&[f32]> = ins32.iter().map(|v| v.as_slice()).collect();
    let prog = Program::new(rt, cg.to_cuda_with(&couts, false), &refs);
    for _ in 0..3 {
        prog.run(rt);
    }
    rt.sync();
    let iters: usize = env_or("PZ_PROFILE_ITERS", 3);
    let whole = prog.time(rt, 10);
    let nk = prog.program.kernels.len();
    // (ms, points, threads, description)
    let mut rows: Vec<(f64, u32, u32, String)> = Vec::new();
    for i in 0..nk {
        let k = &prog.program.kernels[i];
        let ms = prog.time_kernel(rt, i, iters);
        let node = &cg.nodes()[k.node.index()];
        let what = match &node.op {
            Op::Comp(cm) => {
                let d = |v: &[tang_compile::tensor::Dim]| v.iter().map(|x| x.n().to_string()).collect::<Vec<_>>().join("x");
                format!("comp out {} red {} args {}", d(&cm.out), if cm.red.is_empty() { "-".into() } else { d(&cm.red) }, cm.args.len())
            }
            Op::Scan(sc) => format!(
                "scan dim {} of {}",
                sc.dim,
                node.shape.iter().map(|x| x.n().to_string()).collect::<Vec<_>>().join("x")
            ),
            _ => "other".into(),
        };
        rows.push((ms, k.points, k.count, what));
    }
    let sum: f64 = rows.iter().map(|r| r.0).sum();
    let floor = rows.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
    let mut med: Vec<f64> = rows.iter().map(|r| r.0).collect();
    med.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // kernels of one shape together, slowest group first
    let mut groups: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
    for r in &rows {
        let e = groups.entry(r.3.clone()).or_default();
        e.0 += r.0;
        e.1 += 1;
    }
    let mut gl: Vec<(String, (f64, usize))> = groups.into_iter().collect();
    gl.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
    println!(
        "profile: {nr} runs, {nk} kernels; whole step {whole:.3} ms (min of batches); sum of single-kernel minima {sum:.3} ms; fastest kernel {floor:.4} ms, median {:.4} ms",
        med[nk / 2]
    );
    for (name, (ms, n)) in gl.iter().take(25) {
        println!("  {ms:8.3} ms  {n:3} kernels  {name}");
    }
    let top: Vec<String> = gl
        .iter()
        .take(40)
        .map(|(name, (ms, n))| format!("{{\"ms\": {ms:.4}, \"kernels\": {n}, \"what\": \"{name}\"}}"))
        .collect();
    let all: Vec<String> = rows.iter().map(|r| format!("[{:.4}, {}, {}]", r.0, r.1, r.2)).collect();
    let row = format!(
        "{{\"task\": \"{}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"runs\": {nr}, \"kernels\": {nk}, \"step_ms_min\": {whole:.4}, \"sum_kernel_ms_min\": {sum:.4}, \"fastest_kernel_ms\": {floor:.5}, \"median_kernel_ms\": {:.5}, \"groups\": [{}], \"kernel_ms_points_threads\": [{}]}}\n",
        c.task,
        if c.spin { "spin" } else { "rope" },
        med[nk / 2],
        top.join(", "),
        all.join(", ")
    );
    std::fs::write(format!("{}/prof_{}_{tag}.json", out_dir(), c.task), row).unwrap();
}

/// Part of the model that made each node of a training graph: forward nodes
/// by the marks set while building, backward nodes by the forward part
/// whose values they read (a cotangent that reads no forward value takes
/// the part of the cotangent it reads). `(part, backward half)`.
fn parts_of(g: &TensorGraph) -> Vec<(&'static str, bool)> {
    let marks = super::super::ir::MARKS.with(|m| m.borrow().clone());
    let at = |i: usize| -> &'static str {
        let k = marks.partition_point(|&(start, _)| start <= i);
        if k == 0 { "?" } else { marks[k - 1].1 }
    };
    let mut out: Vec<(&'static str, bool)> = Vec::with_capacity(g.nodes().len());
    for (i, node) in g.nodes().iter().enumerate() {
        let name = at(i);
        if name != "#backward" {
            out.push((name, false));
            continue;
        }
        let deps: Vec<usize> = match &node.op {
            Op::Comp(c) => c.args.iter().map(|a| a.src.index()).collect(),
            Op::Reshape(s) => vec![s.index()],
            Op::Scan(sc) => sc.inputs.iter().map(|t| t.index()).collect(),
            _ => Vec::new(),
        };
        // the latest forward computation it reads (inputs and iotas say nothing)
        let fwd = deps
            .iter()
            .filter(|&&d| !out[d].1 && !matches!(g.nodes()[d].op, Op::Input(_) | Op::Iota(_)))
            .max();
        let part = match fwd {
            Some(&d) => out[d].0,
            None => deps.iter().filter(|&&d| out[d].1).map(|&d| out[d].0).next().unwrap_or("head + loss"),
        };
        out.push((part, true));
    }
    out
}

/// `PZ_ACCOUNT=1`: GPU time of one training step by the part of the model
/// that made each kernel. Every graph node carries its part through the
/// compile passes in a schedule field the CUDA lowering ignores
/// (`frag_cfg`); a fused kernel counts for the part of the node it
/// materialises. Kernel times as in [`profile`] (minimum of single launches
/// between GPU events). Writes `acct_<task>_<tag>.json`.
pub fn account(c: &Pz) {
    use tang_compile::tensor::space::{Candidate, Space};
    let t_setup = Instant::now();
    let tag = std::env::var("PZ_TAG").unwrap_or_else(|_| "x".into());
    let batch: usize = env_or("PZ_BATCH", 64);
    let rt = cuda();
    let init = c.init(1);
    let step = pz_train(c, batch, 0.9, 0.999);
    let f = &step.f;
    let mut outs = vec![f.loss, f.state_out];
    outs.extend(step.states.iter().map(|s| s.p2));
    outs.extend(step.states.iter().map(|s| s.m2));
    outs.extend(step.states.iter().map(|s| s.v2));
    let mut set = base_set(c, f, batch, &init);
    let mut rng = Rng::new(5);
    let ps: Vec<Puzzle> = (0..batch)
        .map(|_| match c.geo {
            Some(geo) => sudoku_gen(geo, &mut rng, 0),
            None => maze_gen(c.side, &mut rng, c.side, 2),
        })
        .collect();
    set.push((f.tokens, ps.iter().flat_map(|p| p.x.iter().map(|&v| v as f64)).collect()));
    set.push((f.targets, ps.iter().flat_map(|p| p.y.iter().map(|&v| v as f64)).collect()));
    set.push((step.hyper, vec![0.1, 0.001, 0.001]));
    let ins = inputs(&f.g, &set);

    // part names -> ids, written on every node
    let parts = parts_of(&f.g);
    let mut names: Vec<&'static str> = Vec::new();
    let mut g = f.g.clone();
    let untagged_kernels = {
        let (cg, couts) = crate::opt::compile_passes(&g, &outs, &f.boundaries);
        cg.to_cuda_with(&couts, false).kernels.len()
    };
    let space = Space::builtin();
    let slot = space.current(&g, outs[0]).0.len() - 1; // frag_cfg is the last knob
    for (i, &(name, bwd)) in parts.iter().enumerate() {
        if matches!(g.nodes()[i].op, Op::Input(_) | Op::Iota(_) | Op::Reshape(_)) {
            continue;
        }
        let id = names.iter().position(|n| *n == name).unwrap_or_else(|| {
            names.push(name);
            names.len() - 1
        });
        let t = TensorId::from_index(i);
        let mut cand: Candidate = space.current(&g, t);
        cand.0[slot] = vec![id as u32 + 1, bwd as u32, 0, 0];
        space.apply(&mut g, t, &cand);
    }
    let (mut cg, couts) = crate::opt::compile_passes(&g, &outs, &f.boundaries);
    let ins32 = to_f32(&ins);
    let refs: Vec<&[f32]> = ins32.iter().map(|v| v.as_slice()).collect();
    if env_or("PZ_TUNE", 0) == 1 {
        tune(&rt, &mut cg, &couts, &refs);
    }
    let prog = Program::new(&rt, cg.to_cuda_with(&couts, false), &refs);
    let nk = prog.program.kernels.len();
    for _ in 0..3 {
        prog.run(&rt);
    }
    rt.sync();
    let whole = prog.time(&rt, 10);
    // the part of a compiled node: its tag, or (merged siblings, split reductions lose it) its args'
    let tag_of = |i: usize| -> Option<(usize, bool)> {
        let mut stack = vec![i];
        let mut seen = 0;
        let mut found: Vec<(usize, bool)> = Vec::new();
        while let Some(j) = stack.pop() {
            seen += 1;
            if seen > 200 {
                break;
            }
            let node = &cg.nodes()[j];
            if node.frag_cfg[0] > 0 {
                found.push((node.frag_cfg[0] as usize - 1, node.frag_cfg[1] == 1));
                continue;
            }
            match &node.op {
                Op::Comp(cm) => stack.extend(cm.args.iter().map(|a| a.src.index())),
                Op::Reshape(s) => stack.push(s.index()),
                Op::Scan(sc) => stack.extend(sc.inputs.iter().map(|t| t.index())),
                _ => {}
            }
        }
        // a backward tag wins; among equals the most frequent
        let any_bwd = found.iter().any(|t| t.1);
        let mut best: Option<((usize, bool), usize)> = None;
        for t in found.iter().filter(|t| t.1 == any_bwd) {
            let n = found.iter().filter(|u| *u == t).count();
            if best.is_none_or(|b| n > b.1) {
                best = Some((*t, n));
            }
        }
        best.map(|b| b.0)
    };
    println!("setup {:.0}s", t_setup.elapsed().as_secs_f64());
    let mut timed: std::collections::HashMap<String, f64> = Default::default();
    let mut dumped: Vec<(f64, String, String)> = Vec::new();
    let iters: usize = env_or("PZ_PROFILE_ITERS", 3);
    // (part, backward) -> (kernels, ms, kernels whose tag came from their args)
    let mut table: std::collections::BTreeMap<(String, bool), (usize, f64, usize)> = Default::default();
    let mut shapes: std::collections::BTreeMap<(String, bool, String), (usize, f64)> = Default::default();
    let mut sum = 0.0;
    for i in 0..nk {
        let k = &prog.program.kernels[i];
        // the same source over the same number of points is timed once
        let key = format!("{} {} {}", k.points, k.count, tang_compile::tensor::wgsl::canonical_source(&k.source));
        let ms = *timed.entry(key).or_insert_with(|| prog.time_kernel(&rt, i, iters));
        sum += ms;
        let node = &cg.nodes()[k.node.index()];
        let direct = node.frag_cfg[0] > 0;
        // a backward sum over every cell of the batch is a weight gradient; the compiler
        // merges those of different parts into one kernel, so they get their own row
        let over_cells = red_size(node) >= batch * c.t();
        let (name, bwd) = match tag_of(k.node.index()) {
            Some((_, true)) if over_cells => ("weight gradients (all parts)".to_string(), true),
            Some((id, bwd)) => (names[id].to_string(), bwd),
            None => ("?".to_string(), false),
        };
        let e = table.entry((name.clone(), bwd)).or_default();
        e.0 += 1;
        e.1 += ms;
        e.2 += !direct as usize;
        let d = |v: &[tang_compile::tensor::Dim]| v.iter().map(|x| x.n().to_string()).collect::<Vec<_>>().join("x");
        let what = match &node.op {
            Op::Comp(cm) => format!(
                "out {} red {} args {} split {} tile {:?} reg {:?}",
                d(&cm.out), if cm.red.is_empty() { "-".into() } else { d(&cm.red) }, cm.args.len(), node.split, node.tile, node.reg
            ),
            Op::Scan(sc) => format!("scan dim {} of {}", sc.dim, d(&node.shape)),
            _ => "other".into(),
        };
        dumped.push((ms, format!("{name}: {what}"), k.source.clone()));
        let e = shapes.entry((name, bwd, what)).or_default();
        e.0 += 1;
        e.1 += ms;
    }
    println!(
        "account {tag}: {nk} kernels ({untagged_kernels} without the tags), GPU ms per step {sum:.3} (sum of single-kernel minima), wall step min {whole:.3} ms, cheapest kernel floor x kernels {:.3} ms",
        0.0041 * nk as f64
    );
    // PZ_DUMP=n: sources of the n slowest kernels of different shape
    dumped.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut seen = std::collections::HashSet::new();
    let src: String = dumped
        .iter()
        .filter(|d| seen.insert(d.1.clone()))
        .take(env_or("PZ_DUMP", 0))
        .map(|(ms, what, src)| format!("=== {ms:.4} ms {what}\n{src}\n"))
        .collect();
    if !src.is_empty() {
        std::fs::write(format!("{}/kern_{tag}.txt", out_dir()), src).unwrap();
    }
    let mut rows: Vec<(&(String, bool), &(usize, f64, usize))> = table.iter().collect();
    rows.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    let mut js = Vec::new();
    for ((name, bwd), (n, ms, indirect)) in rows {
        println!("  {ms:8.3} ms {:5.1}%  {n:4} kernels  {} {name}  ({indirect} by their args)", 100.0 * ms / sum, if *bwd { "bwd" } else { "fwd" });
        js.push(format!(
            "{{\"part\": \"{name}\", \"half\": \"{}\", \"kernels\": {n}, \"ms\": {ms:.4}, \"share\": {:.4}, \"tag_from_args\": {indirect}}}",
            if *bwd { "backward" } else { "forward" },
            ms / sum
        ));
    }
    let mut sh: Vec<_> = shapes.iter().collect();
    sh.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    let mut sj = Vec::new();
    for ((name, bwd, what), (n, ms)) in sh.iter().take(env_or("PZ_ACCOUNT_TOP", 400)) {
        println!("    {ms:8.3} ms  {n:3} kernels  {} {name}: {what}", if *bwd { "bwd" } else { "fwd" });
        sj.push(format!("{{\"part\": \"{name}\", \"half\": \"{}\", \"what\": \"{what}\", \"kernels\": {n}, \"ms\": {ms:.4}}}", if *bwd { "backward" } else { "forward" }));
    }
    std::fs::write(
        format!("{}/acct_{}_{tag}.json", out_dir(), c.task),
        format!(
            "{{\"task\": \"{}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"batch\": {batch}, \"kernels\": {nk}, \"kernels_untagged_compile\": {untagged_kernels}, \"gpu_ms_per_step\": {sum:.4}, \"wall_step_ms_min\": {whole:.4}, \"parts\": [{}], \"top_shapes\": [{}]}}\n",
            c.task,
            if c.spin { "spin" } else { "rope" },
            js.join(", "),
            sj.join(", ")
        ),
    )
    .unwrap();
}

/// Elements a comp's reduction runs over (1 without one).
fn red_size(node: &tang_compile::tensor::TNode) -> usize {
    match &node.op {
        Op::Comp(c) => c.red.iter().map(|d| d.n()).product(),
        _ => 1,
    }
}

/// Whether every buffer `bN` a kernel indexes is one of its parameters (the
/// open "identifier b3 is undefined" lowering bug shows up as one that is not).
fn sound(src: &str) -> bool {
    let b = src.as_bytes();
    let mut used = std::collections::HashSet::new();
    let mut other = std::collections::HashSet::new();
    let mut i = 0;
    while i < b.len() {
        let start = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if start && b[i] == b'b' && b.get(i + 1).is_some_and(|c| c.is_ascii_digit()) {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let word = &src[i..j];
            match b.get(j) {
                Some(b'[') => used.insert(word),
                Some(c) if c.is_ascii_alphanumeric() || *c == b'_' => false,
                _ => other.insert(word),
            };
            i = j;
        } else {
            i += 1;
        }
    }
    used.iter().all(|u| other.contains(u))
}

/// Choose each reduction's thread mapping by timing it. The candidates are
/// the compiler's own (`TensorGraph::schedule_candidates`), the maths of a
/// kernel does not change, only how its loop is spread over threads. One
/// program per candidate number, built and dropped one after another so only
/// one is on the GPU at a time. Kernels with the same source are timed once.
pub fn tune(rt: &Runtime, cg: &mut TensorGraph, couts: &[TensorId], refs: &[&[f32]]) {
    use tang_compile::tensor::wgsl::canonical_source;
    use tang_compile::tensor::ScheduleCandidate;
    let t0 = Instant::now();
    let base = cg.to_cuda_with(couts, false);
    let nodes: Vec<TensorId> = base.kernels.iter().map(|k| k.node).collect();
    let current = |g: &TensorGraph, t: TensorId| -> ScheduleCandidate {
        let n = &g.nodes()[t.index()];
        (n.split, n.tile, n.reg)
    };
    let start: Vec<ScheduleCandidate> = nodes.iter().map(|&t| current(cg, t)).collect();
    let cands: Vec<Vec<ScheduleCandidate>> = nodes
        .iter()
        .zip(&start)
        .map(|(&t, s)| cg.schedule_candidates(t).into_iter().filter(|c| c != s).collect())
        .collect();
    let iters: usize = env_or("PZ_TUNE_ITERS", 3);
    let mut seen: std::collections::HashMap<String, f64> = Default::default();
    let mut time = |prog: &Program, i: usize| -> f64 {
        let k = &prog.program.kernels[i];
        let key = format!("{} {} {}", k.points, k.count, canonical_source(&k.source));
        *seen.entry(key).or_insert_with(|| prog.time_kernel(rt, i, iters))
    };
    let mut best: Vec<(f64, ScheduleCandidate)> = {
        let prog = Program::new(rt, base, refs);
        prog.run(rt);
        (0..nodes.len()).map(|i| (if cands[i].is_empty() { 0.0 } else { time(&prog, i) }, start[i])).collect()
    };
    let before: f64 = best.iter().map(|b| b.0).sum();
    let (mut skipped, mut tried) = (0, 0);
    for v in 0..cands.iter().map(|c| c.len()).max().unwrap_or(0) {
        let mut g = cg.clone();
        for (i, c) in cands.iter().enumerate() {
            if let Some(&(s, t, r)) = c.get(v) {
                g.set_schedule(nodes[i], s, t, r);
            }
        }
        let mut p = g.to_cuda_with(couts, false);
        if p.kernels.len() != nodes.len() || p.kernels.iter().zip(&nodes).any(|(k, n)| k.node != *n) {
            println!("tune: candidate {v} changes the kernel list, skipped");
            continue;
        }
        let ok: Vec<bool> = p.kernels.iter().map(|k| sound(&k.source)).collect();
        if ok.iter().any(|o| !o) {
            for i in (0..nodes.len()).filter(|&i| !ok[i]) {
                let (s, t, r) = start[i];
                g.set_schedule(nodes[i], s, t, r);
                skipped += 1;
            }
            p = g.to_cuda_with(couts, false);
        }
        let prog = Program::new(rt, p, refs);
        prog.run(rt);
        for i in (0..nodes.len()).filter(|&i| ok[i] && v < cands[i].len()) {
            tried += 1;
            let ms = time(&prog, i);
            // 3 % better or it stays: ties keep the compiler's choice
            if ms < 0.97 * best[i].0 {
                best[i] = (ms, cands[i][v]);
            }
        }
    }
    let mut changed = 0;
    for (i, &(_, (s, t, r))) in best.iter().enumerate() {
        changed += ((s, t, r) != start[i]) as usize;
        cg.set_schedule(nodes[i], s, t, r);
    }
    println!(
        "tune: {changed} of {} kernels rescheduled ({tried} candidates tried, {skipped} do not compile), reductions {before:.2} -> {:.2} ms, {:.0}s",
        nodes.len(),
        best.iter().map(|b| b.0).sum::<f64>(),
        t0.elapsed().as_secs_f64()
    );
}

/// `PZ_SAME=1`: is the fast training step the same function as the old one?
/// Both graphs, batch 4, through the f64 interpreter (CPU only): the original
/// uncompiled graph against the fast one, uncompiled and after every compile
/// pass (sums cut into one part per sample, from 64 terms on). Compares the loss, the carried
/// state and every updated weight. Weights are perturbed so no gradient is
/// zero by symmetry. Writes `same_<task>_<tag>.json`.
pub fn same(c: &Pz) {
    let b: usize = env_or("PZ_SAME_BATCH", 4);
    let tag = std::env::var("PZ_TAG").unwrap_or_else(|_| "x".into());
    let mut rng = Rng::new(5);
    let ps: Vec<Puzzle> = (0..b).map(|_| sudoku_gen(c.geo.expect("sudoku"), &mut rng, 0)).collect();
    let mut init = c.init(1);
    for v in init.iter_mut().flatten() {
        *v += 0.05 * rng.normal();
    }
    let state: Vec<f64> = (0..b * c.t() * c.dim).map(|_| 0.3 * rng.normal()).collect();
    let run = |on: bool, compiled: bool| -> Vec<Vec<f64>> {
        for k in ["PZ_COEF", "PZ_SHARE", "PZ_SHORT"] {
            std::env::set_var(k, if on { "1" } else { "0" });
        }
        std::env::set_var("PZ_SPLIT", if on { b.to_string() } else { "0".into() });
        std::env::set_var("PZ_SPLIT_MIN", "64");
        let step = pz_train(c, b, 0.9, 0.999);
        let f = &step.f;
        let mut set = base_set(c, f, b, &init);
        set.push((f.tokens, ps.iter().flat_map(|p| p.x.iter().map(|&v| v as f64)).collect()));
        set.push((f.targets, ps.iter().flat_map(|p| p.y.iter().map(|&v| v as f64)).collect()));
        set.push((f.state_in, state.clone()));
        set.push((step.hyper, vec![0.1, 0.001, 0.01]));
        let ins = inputs(&f.g, &set);
        // loss, state, then the first moments: 0.1 x the raw gradients
        let mut outs = vec![f.loss, f.state_out];
        outs.extend(step.states.iter().map(|s| s.m2));
        outs.extend(step.states.iter().map(|s| s.p2));
        if compiled {
            let (cg, co) = crate::opt::compile_passes(&f.g, &outs, &f.boundaries);
            cg.eval(&ins, &co)
        } else {
            f.g.eval(&ins, &outs)
        }
    };
    let old = run(false, false);
    let n = (old.len() - 2) / 2;
    let mut rows = Vec::new();
    for (name, compiled) in [("fast graph", false), ("fast graph, compiled", true)] {
        let new = run(true, compiled);
        // relative error of a whole tensor
        let rel = |i: usize| rel_err(&new[i], &old[i]);
        let worst = |r: std::ops::Range<usize>| r.map(rel).fold(0.0f64, f64::max);
        let smallest = (2..2 + n).map(|i| old[i].iter().map(|v| v * v).sum::<f64>().sqrt()).fold(f64::MAX, f64::min);
        println!(
            "{name} against the original (f64): loss {:.12} / {:.12}, state rel diff {:.1e}, worst gradient rel diff {:.1e} ({n} tensors, smallest norm {smallest:.1e}), worst updated weight {:.1e}",
            new[0][0], old[0][0], rel(1), worst(2..2 + n), worst(2 + n..2 + 2 * n)
        );
        rows.push(format!(
            "{{\"what\": \"{name}\", \"loss_new\": {:.15}, \"loss_old\": {:.15}, \"state_rel\": {:.3e}, \"grad_rel_worst\": {:.3e}, \"weight_rel_worst\": {:.3e}}}",
            new[0][0], old[0][0], rel(1), worst(2..2 + n), worst(2 + n..2 + 2 * n)
        ));
    }
    std::fs::write(format!("{}/same_{}_{tag}.json", out_dir(), c.task), format!("[{}]\n", rows.join(", "))).unwrap();
}

/// `PZ_PRECISE=<w_*.bin>`: float32 error of the original and of the fast step on
/// the GPU at trained weights, against the original graph in f64. The state is
/// zero (first segment) and the f64 state after one and three segments.
pub fn precise(c: &Pz, path: &str) {
    let b: usize = env_or("PZ_SAME_BATCH", 4);
    let tag = std::env::var("PZ_TAG").unwrap_or_else(|_| "x".into());
    let raw = std::fs::read(path).unwrap();
    let mut vals = raw.chunks(4).map(|q| f32::from_le_bytes(q.try_into().unwrap()) as f64);
    let w: Vec<Vec<f64>> = c.init(1).iter().map(|p| p.iter().map(|_| vals.next().expect("weight file too short")).collect()).collect();
    assert!(vals.next().is_none(), "weight file too long");
    let rt = cuda();
    let switches = |on: bool| {
        for k in ["PZ_COEF", "PZ_SHARE", "PZ_SHORT"] {
            std::env::set_var(k, if on { "1" } else { "0" });
        }
        std::env::set_var("PZ_SPLIT", if on { b.to_string() } else { "0".into() });
        std::env::set_var("PZ_SPLIT_MIN", "64");
    };
    let feed = |step: &PzTrain, ps: &[Puzzle], state: &[f64]| {
        let f = &step.f;
        let mut set = base_set(c, f, b, &w);
        set.push((f.tokens, ps.iter().flat_map(|p| p.x.iter().map(|&v| v as f64)).collect()));
        set.push((f.targets, ps.iter().flat_map(|p| p.y.iter().map(|&v| v as f64)).collect()));
        set.push((f.state_in, state.to_vec()));
        set.push((step.hyper, vec![0.1, 0.001, 0.001]));
        let mut outs = vec![f.loss, f.state_out];
        outs.extend(step.states.iter().map(|s| s.m2));
        (inputs(&f.g, &set), outs)
    };
    let mut rng = Rng::new(5);
    let mut rows = Vec::new();
    for batch in 0..env_or("PZ_PRECISE_BATCHES", 3) {
        let ps: Vec<Puzzle> = (0..b).map(|_| sudoku_gen(c.geo.expect("sudoku"), &mut rng, 0)).collect();
        let mut state = vec![0.0f64; b * c.t() * c.dim];
        for seg in 0..4 {
            switches(false);
            let old = pz_train(c, b, 0.9, 0.999);
            let (ins, outs) = feed(&old, &ps, &state);
            let exact = old.f.g.eval(&ins, &outs);
            let mut err = Vec::new();
            if seg != 2 {
                for on in [false, true] {
                    switches(on);
                    let step = pz_train(c, b, 0.9, 0.999);
                    let (ins, outs) = feed(&step, &ps, &state);
                    let (prog, couts) = compile(&rt, &step.f.g, &outs, &step.f.boundaries, &ins);
                    prog.run(&rt);
                    let got: Vec<Vec<f64>> = couts.iter().map(|&o| prog.read(&rt, o).iter().map(|&v| v as f64).collect()).collect();
                    let all = |x: &[Vec<f64>]| x[2..].concat();
                    let worst = (2..got.len()).map(|i| rel_err(&got[i], &exact[i])).fold(0.0f64, f64::max);
                    err.push((rel_err(&all(&got), &all(&exact)), worst, rel_err(&got[1], &exact[1])));
                }
                let (o, n) = (err[0], err[1]);
                println!("batch {batch} segment {seg} loss {:.4}: whole gradient original {:.1e} fast {:.1e} | worst tensor {:.1e} {:.1e} | state {:.1e} {:.1e}", exact[0][0], o.0, n.0, o.1, n.1, o.2, n.2);
                rows.push(format!(
                    "{{\"batch\": {batch}, \"segment\": {seg}, \"loss\": {:.6}, \"grad\": [{:.3e}, {:.3e}], \"worst_tensor\": [{:.3e}, {:.3e}], \"state\": [{:.3e}, {:.3e}]}}",
                    exact[0][0], o.0, n.0, o.1, n.1, o.2, n.2
                ));
            }
            state = exact[1].clone();
        }
    }
    std::fs::write(format!("{}/precise_{}_{tag}.json", out_dir(), c.task), format!("[{}]\n", rows.join(",\n"))).unwrap();
}
