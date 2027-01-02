//! Bracket task of round 1 (`spin_hyper/tasks.rs`, `TASK=close|anc2`),
//! ported: Dyck streams generated on the fly, `K` bracket types, tokens
//! `0..K` open, `K..2K` close; depth in `0..=maxdepth`.
//! - `close`: at every position whose next token is a closing bracket,
//!   predict it (= the type on top of the stack).
//! - `anc2`: at every position of depth >= 2, name the type of the bracket
//!   enclosing the innermost open one.
//!
//! `spin2_code task`: the `LM_*` model settings, `LM_SEEDS=1,2,3`,
//! `LM_STEPS`, `LM_BATCH`, `LM_LR`, `LM_TAG`. Appends one JSON line per seed
//! to `/tmp/opencode/threads2/code/task_<task>_<tag>.jsonl`. Accuracy is
//! the arg-max of the logits read back from the CUDA forward program.
use super::*;

const K: usize = 4;
const TRAIN_DEPTH: usize = 6;
const TRAIN_LEN: usize = 64;

struct Sample {
    x: Vec<f32>,
    y: Vec<f32>,
    m: Vec<f32>,
    deep: Vec<bool>,
}

fn unif(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 33) as f64 / (1u64 << 31) as f64
}

fn sample(rng: &mut Rng, len: usize, maxdepth: usize, p_open: f64, anc: bool) -> Sample {
    let mut stack: Vec<usize> = Vec::new();
    let mut toks = Vec::with_capacity(len + 1);
    let mut state = Vec::with_capacity(len + 1);
    for _ in 0..=len {
        let r = unif(rng);
        let ty = ((rng.next_u64() >> 33) % K as u64) as usize;
        let open = stack.is_empty() || (stack.len() < maxdepth && r < p_open);
        if open {
            stack.push(ty);
            toks.push(ty);
        } else {
            toks.push(K + stack.pop().unwrap());
        }
        let second = if stack.len() >= 2 { stack[stack.len() - 2] } else { 0 };
        state.push((stack.len(), second));
    }
    let mut s = Sample {
        x: toks[..len].iter().map(|&t| t as f32).collect(),
        y: vec![0.0; len],
        m: vec![0.0; len],
        deep: vec![false; len],
    };
    for i in 0..len {
        let (depth, second) = state[i];
        if anc {
            if depth >= 2 {
                s.y[i] = second as f32;
                s.m[i] = 1.0;
                s.deep[i] = depth > TRAIN_DEPTH;
            }
        } else if toks[i + 1] >= K {
            s.y[i] = toks[i + 1] as f32;
            s.m[i] = 1.0;
            s.deep[i] = depth > TRAIN_DEPTH;
        }
    }
    s
}

struct Evaler {
    lm: LmGraph,
    prog: Program,
    couts: Vec<TensorId>,
    batch: usize,
    seq: usize,
}

/// `[accuracy, accuracy beyond the training depth, their counts, mean nll]`.
type Score = [f64; 5];

impl Evaler {
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], batch: usize, seq: usize) -> Self {
        let lm = lm_forward(&cfg.dims(batch, seq, cfg.passes, false));
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let outs = vec![lm.logits, lm.nll];
        let (prog, couts) = compile(rt, &lm.graph, &outs, &[], &inputs);
        Self { lm, prog, couts, batch, seq }
    }

    fn load(&self, rt: &Runtime, params: &[Vec<f64>]) {
        for (&p, v) in self.lm.params.iter().zip(params) {
            let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            self.prog.write(rt, self.prog.input(input_index(&self.lm.graph, p)), &v);
        }
    }

    fn score(&self, rt: &Runtime, samples: &[Sample]) -> Score {
        let (b, t, vocab) = (self.batch, self.seq, 2 * K);
        let tok = self.prog.input(input_index(&self.lm.graph, self.lm.tokens));
        let tgt = self.prog.input(input_index(&self.lm.graph, self.lm.targets));
        let (mut hit, mut n, mut hit_d, mut n_d, mut nll_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for chunk in samples.chunks(b) {
            let mut x = vec![0.0f32; b * t];
            let mut y = vec![0.0f32; b * t];
            for (i, s) in chunk.iter().enumerate() {
                x[i * t..(i + 1) * t].copy_from_slice(&s.x);
                y[i * t..(i + 1) * t].copy_from_slice(&s.y);
            }
            self.prog.write(rt, tok, &x);
            self.prog.write(rt, tgt, &y);
            self.prog.run(rt);
            let logits = self.prog.read(rt, self.couts[0]);
            let nll = self.prog.read(rt, self.couts[1]);
            for (i, s) in chunk.iter().enumerate() {
                for j in 0..t {
                    if s.m[j] == 0.0 {
                        continue;
                    }
                    let row = &logits[(i * t + j) * vocab..(i * t + j + 1) * vocab];
                    let mut best = 0;
                    for (c, v) in row.iter().enumerate() {
                        if *v > row[best] {
                            best = c;
                        }
                    }
                    let fin = row.iter().all(|v| v.is_finite());
                    let ok = (fin && best == s.y[j] as usize) as u8 as f64;
                    hit += ok;
                    n += 1.0;
                    nll_sum += if fin { nll[i * t + j] as f64 } else { 0.0 };
                    if s.deep[j] {
                        hit_d += ok;
                        n_d += 1.0;
                    }
                }
            }
        }
        [hit / n.max(1.0), hit_d / n_d.max(1.0), n, n_d, nll_sum / n.max(1.0)]
    }
}

pub fn run_task(mut cfg: Cfg) {
    let task = std::env::var("TASK").unwrap_or_else(|_| "close".into());
    let anc = task == "anc2";
    cfg.vocab = 2 * K;
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 32);
    let lr: f64 = env_or("LM_LR", 0.003);
    let seeds: Vec<u64> = std::env::var("LM_SEEDS")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let (beta1, beta2) = (0.9f64, 0.999f64);
    let ctx = TRAIN_LEN;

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

    // test sets: (name, len, maxdepth, p_open)
    let sets: [(&str, usize, usize, f64); 4] = [
        ("in", TRAIN_LEN, TRAIN_DEPTH, 0.5),
        ("deep", TRAIN_LEN, 20, 0.7),
        ("long", 4 * TRAIN_LEN, TRAIN_DEPTH, 0.5),
        ("longdeep", 4 * TRAIN_LEN, 20, 0.6),
    ];
    let n_test: usize = env_or("LM_EVAL", 512);
    let tests: Vec<Vec<Sample>> = sets
        .iter()
        .enumerate()
        .map(|(i, &(_, len, md, p))| {
            let mut rng = Rng::new(5000 + i as u64);
            (0..n_test).map(|_| sample(&mut rng, len, md, p, anc)).collect()
        })
        .collect();
    let ev_short = Evaler::new(&rt, &cfg, &init, 64, TRAIN_LEN);
    let ev_long = Evaler::new(&rt, &cfg, &init, 16, 4 * TRAIN_LEN);

    for &seed in &seeds {
        cfg.seed = seed;
        let init = cfg.init();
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
        let log = steps / 5;
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let lr_t = lr * (0.05 + 0.95 * cos);
            let mut count = 0.0f32;
            for b in 0..batch {
                let smp = sample(&mut rng, ctx, TRAIN_DEPTH, 0.5, anc);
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
            if (s + 1) % 20 == 0 || s + 1 == steps {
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
        ev_short.load(&rt, &params);
        ev_long.load(&rt, &params);
        if seed == seeds[0] {
            // the f64 interpreter of the forward graph against the CUDA evaluator (8 windows)
            let nb = 8;
            let lmf = lm_forward(&cfg.dims(nb, ctx, cfg.passes, false));
            let w = &tests[1][..nb];
            let mut set = weights_of(&lmf, &params);
            let flat = |f: fn(&Sample) -> &Vec<f32>| -> Vec<f64> {
                w.iter().flat_map(|s| f(s).iter().map(|&v| v as f64)).collect()
            };
            set.push((lmf.tokens, flat(|s| &s.x)));
            set.push((lmf.targets, flat(|s| &s.y)));
            let ins = inputs_of(&lmf.graph, &set);
            let got = lmf.graph.eval(&ins, &[lmf.nll]);
            let (mut a, mut c) = (0.0, 0.0);
            for (i, s) in w.iter().enumerate() {
                for j in 0..ctx {
                    if s.m[j] > 0.0 {
                        a += got[0][i * ctx + j];
                        c += 1.0;
                    }
                }
            }
            let cu = Evaler::new(&rt, &cfg, &params, nb, TRAIN_LEN).score(&rt, w);
            println!("check deep (8 windows): interpreter nll {:.5} | CUDA nll {:.5}", a / c, cu[4]);
        }
        let mut cols = Vec::new();
        for (i, &(name, len, _, _)) in sets.iter().enumerate() {
            let ev = if len == TRAIN_LEN { &ev_short } else { &ev_long };
            let r = ev.score(&rt, &tests[i]);
            cols.push(format!(
                "\"{name}_acc\": {:.4}, \"{name}_acc_deep\": {:.4}, \"{name}_n\": {}, \"{name}_n_deep\": {}, \"{name}_nll\": {:.4}",
                r[0], r[1], r[2], r[3], r[4]
            ));
        }
        let row = format!(
            "{{\"task\": \"{task}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"heads\": {}, \"ff\": {}, \"lr\": {lr}, \"steps\": {steps}, \"batch\": {batch}, \"params\": {n_params}, \"seed\": {seed}, \"train_nll\": {last:.4}, \"steps_per_second\": {:.1}, {}}}",
            cfg.model,
            cfg.dim,
            cfg.layers,
            env_or("LM_HEADS", 1usize),
            env_or("LM_FF", 0usize),
            steps as f64 / secs,
            cols.join(", ")
        );
        println!("{row}");
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("/tmp/opencode/threads2/code/task_{task}_{tag}.jsonl"))
            .unwrap();
        writeln!(file, "{row}").unwrap();
    }
}
