//! Automaton tasks for the `reset` thread (Krohn–Rhodes: group × reset),
//! generated on the fly, trained on the GPU like the char contest.
//!
//! `TASK=ff`  flip-flop, 8 values: tokens `W_v` (0..8), ignore `I_v` (8..16,
//!            distractors that carry a value), `READ` (16). Target at `READ`:
//!            the last written value. Loss only at `READ`.
//! `TASK=z5`  running sum mod 5 of the tokens `a ∈ 0..5`, set to 0 by `RESET`
//!            (token 5). Target at every position: the state after the token.
//! `TASK=s3`  running product in S3 of the generators (01) (token 0) and (12)
//!            (token 1), set to the identity by `RESET` (token 2); 6 classes.
//! Trained at length 64 with event probability `P` (writes/reads for `ff`,
//! resets otherwise; default 0.1); scored at 64, 256, 1024 with the same `P`
//! and at 1024 with `P/8` ("sparse": gaps longer than any training window).
//! Accuracy counts a position as right when the target's probability is
//! above 1/2 (so the target is the arg-max).
use std::time::Instant;

use super::*;
use super::fsm::Fsm;

pub struct Sample {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub m: Vec<f32>,
}

fn unif(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn pick(rng: &mut Rng, n: u64) -> usize {
    ((rng.next_u64() >> 33) % n) as usize
}

const S3: [[usize; 3]; 6] = [[0, 1, 2], [1, 0, 2], [0, 2, 1], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

fn sample(task: &str, rng: &mut Rng, len: usize, p: f64) -> Sample {
    let (mut x, mut y, mut m) = (vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]);
    match task {
        "ff" => {
            let mut last = 0;
            for i in 0..len {
                let u = unif(rng);
                let v = pick(rng, 8);
                if i == 0 || u < p {
                    last = v;
                    x[i] = v as f32;
                } else if u < 2.0 * p {
                    x[i] = 16.0;
                    y[i] = last as f32;
                    m[i] = 1.0;
                } else {
                    x[i] = (8 + v) as f32;
                }
            }
        }
        "z5" => {
            let mut s = 0;
            for i in 0..len {
                let u = unif(rng);
                let a = pick(rng, 5);
                if u < p {
                    s = 0;
                    x[i] = 5.0;
                } else {
                    s = (s + a) % 5;
                    x[i] = a as f32;
                }
                y[i] = s as f32;
                m[i] = 1.0;
            }
        }
        "s3" => {
            let mut s = [0usize, 1, 2];
            for i in 0..len {
                let u = unif(rng);
                let a = pick(rng, 2);
                if u < p {
                    s = [0, 1, 2];
                    x[i] = 2.0;
                } else {
                    s.swap(a, a + 1);
                    x[i] = a as f32;
                }
                y[i] = S3.iter().position(|e| *e == s).unwrap() as f32;
                m[i] = 1.0;
            }
        }
        _ => panic!("TASK=ff|z5|s3"),
    }
    Sample { x, y, m }
}

/// A forward program at one (batch, length) whose weights can be reloaded.
struct Evaler {
    lm: LmGraph,
    prog: Program,
    nll: TensorId,
    batch: usize,
    len: usize,
}

impl Evaler {
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], batch: usize, len: usize) -> Self {
        let lm = lm_forward(&cfg.dims(batch, len, cfg.passes, false));
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let (prog, couts) = compile(rt, &lm.graph, &[lm.nll], &lm.boundaries, &inputs);
        Self { lm, prog, nll: couts[0], batch, len }
    }

    fn load(&self, rt: &Runtime, params: &[Vec<f64>]) {
        for (t, p) in self.lm.params.iter().zip(params) {
            let p: Vec<f32> = p.iter().map(|&v| v as f32).collect();
            let k = input_index(&self.lm.graph, *t);
            // weights the forward program never reads have no buffer
            if self.prog.has_input(k) {
                self.prog.write(rt, self.prog.input(k), &p);
            }
        }
    }

    /// (accuracy, mean nll, non-finite count) over the masked positions.
    fn score(&self, rt: &Runtime, set: &[Sample]) -> (f64, f64, usize, f64) {
        let (b, t) = (self.batch, self.len);
        let (tok, tgt) = (
            self.prog.input(input_index(&self.lm.graph, self.lm.tokens)),
            self.prog.input(input_index(&self.lm.graph, self.lm.targets)),
        );
        let (mut right, mut total, mut sum, mut bad) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        let mut strings = 0usize;
        for chunk in set.chunks(b) {
            let (mut x, mut y) = (vec![0.0f32; b * t], vec![0.0f32; b * t]);
            for (i, s) in chunk.iter().enumerate() {
                x[i * t..(i + 1) * t].copy_from_slice(&s.x);
                y[i * t..(i + 1) * t].copy_from_slice(&s.y);
            }
            self.prog.write(rt, tok, &x);
            self.prog.write(rt, tgt, &y);
            self.prog.run(rt);
            let nll = self.prog.read(rt, self.nll);
            for (i, s) in chunk.iter().enumerate() {
                let mut all = true;
                for k in 0..t {
                    if s.m[k] == 0.0 {
                        continue;
                    }
                    let v = nll[i * t + k] as f64;
                    total += 1.0;
                    if !v.is_finite() {
                        bad += 1;
                        all = false;
                        continue;
                    }
                    sum += v;
                    if v < std::f64::consts::LN_2 {
                        right += 1.0;
                    } else {
                        all = false;
                    }
                }
                strings += all as usize;
            }
        }
        (right / total.max(1.0), sum / total.max(1.0), bad, strings as f64 / set.len().max(1) as f64)
    }
}

pub fn run_task(mut cfg: Cfg) {
    let task = std::env::var("TASK").unwrap();
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 32);
    let lr: f64 = env_or("LM_LR", 0.003);
    let p: f64 = env_or("P", 0.1);
    let ctx: usize = env_or("LM_CTX", 64);
    let seeds: Vec<u64> = std::env::var("LM_SEEDS")
        .unwrap_or_else(|_| "1,2,3".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let fsm_name = std::env::var("FSM").unwrap_or_else(|_| "gc".into());
    let is_fsm = task == "fsm";
    let mut fsm = is_fsm.then(|| Fsm::build(&fsm_name, env_or("FSM_SEED", seeds[0])));
    let draw = |fsm: &Option<Fsm>, rng: &mut Rng, len: usize, pp: f64| match fsm {
        Some(m) => {
            let (x, y) = m.sample(rng, len);
            Sample { x, y, m: vec![1.0; len] }
        }
        None => sample(&task, rng, len, pp),
    };
    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("task {task} params {n_params}");
    let rt = cuda();
    let step = lm_train(&cfg.dims(batch, ctx, cfg.passes, false), beta1, beta2, 1e-8);
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, msk, hyper) = (
        input(&prog, lm.tokens),
        input(&prog, lm.targets),
        input(&prog, lm.mask),
        input(&prog, step.hyper),
    );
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

    // test sets: (name, length, event probability, samples, batch)
    let mut sets: Vec<(&str, usize, f64, usize, usize)> = vec![
        ("in", ctx, p, 256, 64),
        ("x4", 4 * ctx, p, 64, 16),
        ("x16", 16 * ctx, p, 32, 4),
    ];
    if is_fsm {
        sets.push(("x64", 64 * ctx, p, 16, 2));
        if env_or("FSM_X256", 0) == 1 {
            sets.push(("x256", 256 * ctx, p, 8, 2));
        }
    } else {
        sets.push(("x16sparse", 16 * ctx, p / 8.0, 32, 4));
    }
    let make_tests = |fsm: &Option<Fsm>| -> Vec<Vec<Sample>> {
        sets.iter()
            .enumerate()
            .map(|(i, &(_, len, pp, k, _))| {
                let mut rng = Rng::new(5000 + i as u64);
                (0..k).map(|_| draw(fsm, &mut rng, len, pp)).collect()
            })
            .collect()
    };
    let mut tests = make_tests(&fsm);
    let mut evs: Vec<Evaler> = Vec::new();
    for &(_, len, _, _, bsz) in &sets {
        if evs.iter().any(|e: &Evaler| e.len == len) {
            continue;
        }
        evs.push(Evaler::new(&rt, &cfg, &init, bsz, len));
    }

    for &seed in &seeds {
        cfg.seed = seed;
        if is_fsm && fsm_name == "rand" && std::env::var("FSM_SEED").is_err() {
            // a fresh machine per seed
            fsm = Some(Fsm::build(&fsm_name, seed));
            tests = make_tests(&fsm);
        }
        if let Some(m) = &fsm {
            assert!(m.n <= vocab() && m.delta.len() <= vocab(), "LM_VOCAB too small");
            println!(
                "machine {fsm_name} seed {seed}: states {} symbols {} kind {} monoid {}{} reachable {}",
                m.n,
                m.delta.len(),
                m.kind,
                m.monoid,
                if m.monoid_complete { "" } else { "+" },
                m.reachable
            );
        }
        let init = cfg.init();
        // a swap exchanges buffers: fresh program state per seed by rewriting all
        for (s, p0) in step.states.iter().zip(&init) {
            let p0: Vec<f32> = p0.iter().map(|&v| v as f32).collect();
            let zero = vec![0.0f32; p0.len()];
            prog.write(&rt, input(&prog, s.p), &p0);
            prog.write(&rt, input(&prog, s.m), &zero);
            prog.write(&rt, input(&prog, s.v), &zero);
        }
        let mut rng = Rng::new(900 + seed);
        let t0 = Instant::now();
        let (mut x, mut y, mut m) = (
            vec![0.0f32; batch * ctx],
            vec![0.0f32; batch * ctx],
            vec![0.0f32; batch * ctx],
        );
        let mut running = 0.0f64;
        let mut last = f64::NAN;
        let log = (steps / 5).max(20);
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let lr_t = lr * (0.05 + 0.95 * cos);
            let mut count = 0.0f32;
            for b in 0..batch {
                let smp = draw(&fsm, &mut rng, ctx, p);
                x[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.x);
                y[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.y);
                m[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.m);
                count += smp.m.iter().sum::<f32>();
            }
            // loss = mean over the masked positions (the graph divides by ctx)
            let w = ctx as f32 / count.max(1.0);
            m.iter_mut().for_each(|v| *v *= w);
            prog.write(&rt, tok, &x);
            prog.write(&rt, tgt, &y);
            prog.write(&rt, msk, &m);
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
            if (s + 1) % 20 == 0 {
                running += prog.read(&rt, couts[0])[0] as f64;
            }
            for &(old, new) in &swaps {
                prog.swap(old, new);
            }
            if (s + 1) % log == 0 {
                last = running / (log / 20) as f64;
                println!(
                    "seed {seed} step {} train_nll {:.4} elapsed {:.0}s",
                    s + 1,
                    last,
                    t0.elapsed().as_secs_f64()
                );
                running = 0.0;
            }
        }
        rt.sync();
        let secs = t0.elapsed().as_secs_f64();
        let params: Vec<Vec<f64>> = step
            .states
            .iter()
            .map(|s| to_f64(&prog.read(&rt, input(&prog, s.p))))
            .collect();
        let mut cols = Vec::new();
        for (i, &(name, _, _, _, _)) in sets.iter().enumerate() {
            let ev = evs.iter().find(|e| e.len == sets[i].1).unwrap();
            ev.load(&rt, &params);
            let (acc, nll, bad, strs) = ev.score(&rt, &tests[i]);
            cols.push(format!(
                "\"{name}_acc\": {acc:.4}, \"{name}_str\": {strs:.4}, \"{name}_nll\": {nll:.4}, \"{name}_nonfinite\": {bad}"
            ));
        }
        if is_fsm && env_or("LM_SNAPSIM", 0) == 1 {
            // the same weights run on the host in f64, plain and with the frames
            // snapped to the finite set seen on training-length strings
            let mut sim = super::snapsim::Sim::new(&cfg, &params, vocab());
            for (i, &(name, _, _, _, _)) in sets.iter().enumerate() {
                let (a0, s0, _) = sim.score(&tests[i], false);
                println!("snap sim {name}: host plain tok {a0:.4} str {s0:.4}");
                cols.push(format!("\"{name}_host_acc\": {a0:.4}, \"{name}_host_str\": {s0:.4}"));
            }
            // codebooks at three radii (key suffix = radius·10)
            for eps in [0.5f64, 1.0, 1.5] {
                let key = format!("snap{:02}", (eps * 10.0) as usize);
                sim.books.iter_mut().for_each(|b| b.clear());
                let mut crng = Rng::new(31_000 + seed);
                for _ in 0..env_or("LM_SNAP_STRINGS", 400) {
                    let s = draw(&fsm, &mut crng, ctx, p);
                    sim.run(&s.x, &s.y, 1, eps, env_or("LM_SNAP_CAP", 1000));
                }
                let sizes: Vec<String> = sim.books.iter().map(|b| b.len().to_string()).collect();
                println!("snap sim radius {eps}: codebook sizes per level [{}]", sizes.join(", "));
                cols.push(format!("\"{key}_book\": [{}]", sizes.join(", ")));
                for (i, &(name, _, _, _, _)) in sets.iter().enumerate() {
                    let (a1, s1, w) = sim.score(&tests[i], true);
                    println!("snap sim radius {eps} {name}: snapped tok {a1:.4} str {s1:.4} (largest snap distance {w:.3})");
                    cols.push(format!(
                        "\"{name}_{key}_acc\": {a1:.4}, \"{name}_{key}_str\": {s1:.4}, \"{name}_{key}_dist\": {w:.4}"
                    ));
                }
            }
        }
        if let Some(m) = &fsm {
            cols.push(format!(
                "\"fsm\": \"{fsm_name}\", \"states\": {}, \"symbols\": {}, \"kind\": \"{}\", \"monoid\": {}, \"monoid_complete\": {}",
                m.n,
                m.delta.len(),
                m.kind,
                m.monoid,
                m.monoid_complete
            ));
        }
        let row = format!(
            "{{\"task\": \"{task}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"params\": {n_params}, \"seed\": {seed}, \"steps\": {steps}, \"lr\": {lr}, \"train_nll\": {last:.4}, {}, \"steps_per_second\": {:.1}}}",
            cfg.model,
            cfg.dim,
            cols.join(", "),
            steps as f64 / secs
        );
        println!("{row}");
        std::fs::write(
            format!("/tmp/opencode/threads3/ring/task_{task}_{tag}_{seed}.json"),
            row + "\n",
        )
        .unwrap();
    }
}

/// The new graph code against references on a tiny config: CUDA (f32) vs the
/// f64 interpreter (loss, nll), and the graph's gradients vs central finite
/// differences of the interpreter's loss, with the weights perturbed so the
/// gates are away from their start.
pub fn check(cfg: &Cfg) {
    let (batch, ctx) = (2usize, 12usize);
    let mut noise = Rng::new(4242);
    let mut params = cfg.init();
    for v in params.iter_mut().flatten() {
        *v += 0.3 * noise.normal();
    }
    let step = lm_train(&cfg.dims(batch, ctx, cfg.passes, false), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let mut rng = Rng::new(7);
    let v = vocab() as u64;
    let x: Vec<f64> = (0..batch * ctx).map(|_| pick(&mut rng, v) as f64).collect();
    let y: Vec<f64> = (0..batch * ctx).map(|_| pick(&mut rng, v) as f64).collect();
    let inputs_for = |params: &[Vec<f64>]| {
        let mut set = weights_of(lm, params);
        set.push((lm.tokens, x.clone()));
        set.push((lm.targets, y.clone()));
        set.push((lm.mask, vec![1.0; batch * ctx]));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        inputs_of(&lm.graph, &set)
    };
    let inputs = inputs_for(&params);
    let mut outs = vec![lm.loss, lm.nll];
    outs.extend(&step.grads);
    let got = lm.graph.eval(&inputs, &outs);
    println!("interpreter loss {:.9}", got[0][0]);
    // finite differences on a few coordinates of every weight
    let h = 1e-5;
    let mut worst = 0.0f64;
    for (pi, p) in params.iter().enumerate() {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for k in 0..p.len().min(6) {
            let idx = (k * 7919) % p.len();
            let mut pp = params.clone();
            pp[pi][idx] += h;
            let up = lm.graph.eval(&inputs_for(&pp), &[lm.loss])[0][0];
            pp[pi][idx] -= 2.0 * h;
            let dn = lm.graph.eval(&inputs_for(&pp), &[lm.loss])[0][0];
            let fd = (up - dn) / (2.0 * h);
            let an = got[2 + pi][idx];
            num += (fd - an) * (fd - an);
            den += fd * fd;
        }
        let e = num.sqrt() / den.sqrt().max(1e-9);
        worst = worst.max(e);
        println!("  weight {pi:>2} (len {:>5}) grad vs finite diff rel err {e:.2e} (|fd| {:.2e})", p.len(), den.sqrt());
    }
    println!("worst gradient rel err vs finite differences {worst:.2e}");
    if std::env::var("LM_NO_CUDA").is_ok() {
        return;
    }
    let rt = cuda();
    let (prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    prog.run(&rt);
    let c: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(&rt, *o))).collect();
    println!(
        "CUDA loss {:.9} (diff {:.2e}); nll max abs diff {:.2e}",
        c[0][0],
        (c[0][0] - got[0][0]).abs(),
        max_abs_diff(&c[1], &got[1])
    );
    let wg = (2..outs.len()).map(|i| rel_err(&c[i], &got[i])).fold(0.0, f64::max);
    println!("CUDA vs interpreter worst gradient rel err {wg:.2e}");
}
