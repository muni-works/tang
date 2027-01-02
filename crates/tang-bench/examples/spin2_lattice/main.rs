//! Group word problems on S_n (n = 3 or 5) on CUDA: the task of
//! `tang-train`'s `spin_falsifier` (`run_group`, `make_sn_seq`,
//! `perm_rank`, `SeqClassifier`). Tokens are BOS, random adjacent
//! transpositions, QUERY; the label (n! classes) is read at the QUERY
//! position. Every model here is causal, so a training batch of mixed
//! lengths is padded AFTER the query and the loss reads each row's own
//! query position: exact, no per-token step sizes needed.
//!
//! Env: `GRP_N GRP_MODEL=spin|rope GRP_DIM GRP_FIBERS GRP_PASSES GRP_LAYERS
//! GRP_HEADS GRP_LR GRP_DECAY GRP_STEPS GRP_BATCH GRP_MAXLEN GRP_SEEDS=a-b
//! GRP_TAG GRP_EVAL=16,64,.. GRP_CONN (scale on the conn_u/conn_v init)
//! GRP_CAP (rate limiter) GRP_CURR (length curriculum) GRP_SPINOR=k (true
//! spinor frames of Spin(k)) GRP_QUAD=1 (head reads h_i·h_j) GRP_MINLEN`.
//! Writes `/tmp/opencode/threads2/lattice/grp_<tag>_<seed>.json` and the
//! trained weights `grp_<tag>_<seed>.bin`.
//!
//! `spin_s5spin analyze <weights.bin>` (same env) decodes the frames on
//! the host in f64: per-token rotor angles, the group relations, and the
//! growth of the frame error along random words.
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod ir;
use ir::{input_index, lm_forward, lm_train, Arch, LmDims, LmGraph};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Module, Parameter, Rng, SpinBlock};

const OUT: &str = "/tmp/opencode/threads2/lattice";

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[derive(Clone)]
struct Cfg {
    n: usize,
    gens: Vec<(usize, usize)>,
    classes: usize,
    vocab: usize,
    model: String,
    dim: usize,
    layers: usize,
    fibers: usize,
    passes: usize,
    heads: usize,
    spinor: usize,
    quad: bool,
    conn: f64,
    emb_scale: f64,
}

impl Cfg {
    fn from_env() -> Self {
        let n: usize = env_or("GRP_N", 5);
        let gens: Vec<(usize, usize)> = (0..n - 1).map(|a| (a, a + 1)).collect();
        Self {
            n,
            classes: (1..=n).product(),
            vocab: gens.len() + 2,
            gens,
            model: std::env::var("GRP_MODEL").unwrap_or_else(|_| "spin".into()),
            dim: env_or("GRP_DIM", 16),
            layers: env_or("GRP_LAYERS", 1),
            fibers: env_or("GRP_FIBERS", 1),
            passes: env_or("GRP_PASSES", 2),
            heads: env_or("GRP_HEADS", 1),
            spinor: env_or("GRP_SPINOR", 0),
            quad: env_or("GRP_QUAD", 0) == 1,
            conn: env_or("GRP_CONN", 1.0),
            emb_scale: env_or("GRP_EMB", 0.35),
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
                ns_steps: env_or("LM_NS", 6),
                per_window: false,
                qk: false,
                spinor: self.spinor,
            }
        } else {
            Arch::Rope
        };
        LmDims {
            arch,
            vocab: self.vocab,
            d_model: self.dim,
            layers: self.layers,
            batch,
            seq,
            heads: self.heads,
            classes: self.classes,
            quad_head: self.quad,
        }
    }

    /// `SeqClassifier::new(.., SpinBlock::new(dim, 1, 4, 4, false, 100 + seed), 200 + seed)`.
    fn init(&self, seed: u64) -> Vec<Vec<f64>> {
        let d = self.dim;
        let randn = |shape: &[usize], seed: u64, scale: f64| -> Vec<f64> {
            let p = Parameter::<f64>::randn(Shape::from_slice(shape), seed);
            p.data.data().iter().map(|v| v * scale).collect()
        };
        let mut out = vec![randn(&[self.vocab, d], 200 + seed, self.emb_scale)];
        for l in 0..self.layers {
            let seed = 100 + seed + 50 * l as u64;
            if self.spin() {
                let block = SpinBlock::<f64>::new(d, self.fibers, 4, 4, false, seed);
                let mut ps: Vec<Vec<f64>> = block.parameters().iter().map(|p| p.data.data().to_vec()).collect();
                if self.spinor > 0 {
                    let k = self.fibers * self.spinor;
                    ps[0] = randn(&[k, d], seed, 0.25);
                    ps[1] = randn(&[k, d], seed + 1, 0.25);
                }
                for p in ps.iter_mut().take(2) {
                    p.iter_mut().for_each(|v| *v *= self.conn);
                }
                out.extend(ps);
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
        let hd = if self.quad { d * d } else { d };
        out.push(randn(&[self.classes, hd], 300 + seed, 0.35));
        out.push(vec![0.0; self.classes]);
        out
    }
}

fn perm_rank(p: &[usize]) -> usize {
    let n = p.len();
    let mut rank = 0;
    for i in 0..n {
        let smaller = (i + 1..n).filter(|&j| p[j] < p[i]).count();
        rank = rank * (n - i) + smaller;
    }
    rank
}

fn apply(state: &mut [usize], (a, b): (usize, usize)) {
    for s in state.iter_mut() {
        if *s == a {
            *s = b
        } else if *s == b {
            *s = a
        }
    }
}

/// `make_sn_seq`: tokens (BOS, generators, QUERY) and the label.
fn make_sn_seq(rng: &mut Rng, n: usize, gens: &[(usize, usize)], len: usize) -> (Vec<usize>, usize) {
    let mut state: Vec<usize> = (0..n).collect();
    let mut toks = Vec::with_capacity(len + 2);
    toks.push(0);
    for _ in 0..len {
        let g = ((rng.next_u64() >> 33) as usize) % gens.len();
        apply(&mut state, gens[g]);
        toks.push(1 + g);
    }
    toks.push(gens.len() + 1);
    (toks, perm_rank(&state))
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
        assert_eq!(out[k].len(), v.len(), "input {k} length");
        out[k] = v.clone();
    }
    out
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&y| y as f32).collect()
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&y| y as f64).collect()
}

fn weights_of(lm: &LmGraph, params: &[Vec<f64>]) -> Vec<(TensorId, Vec<f64>)> {
    assert_eq!(lm.params.len(), params.len(), "parameter count");
    let mut set: Vec<(TensorId, Vec<f64>)> = lm.params.iter().copied().zip(params.iter().cloned()).collect();
    set.extend(lm.consts.iter().cloned());
    set
}

fn compile(rt: &Runtime, g: &TensorGraph, outs: &[TensorId], barriers: &[TensorId], inputs: &[Vec<f64>]) -> (Program, Vec<TensorId>) {
    let t0 = Instant::now();
    let (cg, couts) = compile_with_barriers(g, outs, barriers);
    let inputs: Vec<Vec<f32>> = inputs.iter().map(|v| to_f32(v)).collect();
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let program = cg.to_cuda_with(&couts, false);
    let kernels = program.kernels.len();
    let prog = Program::new(rt, program, &refs);
    println!("compiled: {kernels} kernels in {:.1}s", t0.elapsed().as_secs_f64());
    (prog, couts)
}

/// A forward program at one length.
struct Evaluator {
    lm: LmGraph,
    prog: Program,
    logits: TensorId,
    batch: usize,
    seq: usize,
    len: usize,
}

impl Evaluator {
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], len: usize) -> Self {
        let seq = len + 2;
        let batch = if len <= 64 {
            50
        } else if len <= 256 {
            25
        } else if len <= 1024 {
            10
        } else if len <= 4096 {
            2
        } else {
            env_or("GRP_BIGBATCH", 2)
        };
        let lm = lm_forward(&cfg.dims(batch, seq));
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let (prog, couts) = compile(rt, &lm.graph, &[lm.logits], &lm.boundaries, &inputs);
        Self {
            lm,
            prog,
            logits: couts[0],
            batch,
            seq,
            len,
        }
    }

    /// `(label, prediction)` of `count` random words (seed as in the CPU run).
    fn run(&self, rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], count: usize, seed: u64) -> Vec<(usize, usize)> {
        let g = &self.lm.graph;
        for (t, p) in self.lm.params.iter().zip(params) {
            self.prog.write(rt, self.prog.input(input_index(g, *t)), &to_f32(p));
        }
        let tok = self.prog.input(input_index(g, self.lm.tokens));
        let mut rng = Rng::new(seed);
        let mut out = Vec::new();
        let mut done = 0;
        while done < count {
            let mut x = vec![0.0f32; self.batch * self.seq];
            let mut labels = Vec::new();
            for b in 0..self.batch {
                let (toks, label) = make_sn_seq(&mut rng, cfg.n, &cfg.gens, self.len);
                for (i, t) in toks.iter().enumerate() {
                    x[b * self.seq + i] = *t as f32;
                }
                labels.push(label);
            }
            self.prog.write(rt, tok, &x);
            self.prog.run(rt);
            let c = cfg.classes;
            for (b, &label) in labels.iter().enumerate() {
                // only the query row
                let at = (b * self.seq + self.seq - 1) * c;
                let row = self.prog.read_words(rt, self.logits, at..at + c);
                let pred = (0..c).max_by(|&i, &j| row[i].partial_cmp(&row[j]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
                if done < count {
                    out.push((label, pred));
                    done += 1;
                }
            }
        }
        out
    }
}

fn eval_count(len: usize) -> usize {
    if len <= 256 {
        200
    } else if len <= 1024 {
        100
    } else if len <= 4096 {
        env_or("GRP_N4096", 100)
    } else {
        env_or("GRP_NBIG", 40)
    }
}

/// `eval <weights.bin>`: accuracy of stored weights at `GRP_EVAL` lengths (no training).
fn eval_only(cfg: &Cfg, path: &str) {
    let params = read_bin(path);
    let evals: Vec<usize> = std::env::var("GRP_EVAL")
        .unwrap_or_else(|_| "64,256,1024,4096".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let tag = std::env::var("GRP_TAG").unwrap_or_default();
    let rt = Runtime::cuda().expect("needs CUDA");
    let mut cols = Vec::new();
    for &len in &evals {
        let ev = Evaluator::new(&rt, cfg, &params, len);
        let t0 = Instant::now();
        let pairs = ev.run(&rt, cfg, &params, eval_count(len), 41 + len as u64);
        cols.push(format!("\"length_{len}\": {:.4}", acc(&pairs)));
        println!("len {len}: {:.2}% of {} ({:.0}s)", acc(&pairs), pairs.len(), t0.elapsed().as_secs_f64());
    }
    let row = format!("{{\"tag\": \"{tag}\", \"weights\": \"{path}\", {}}}", cols.join(", "));
    println!("{row}");
    if !tag.is_empty() {
        std::fs::write(format!("{OUT}/eval_{tag}.json"), row + "\n").unwrap();
    }
}

fn acc(pairs: &[(usize, usize)]) -> f64 {
    100.0 * pairs.iter().filter(|(l, p)| l == p).count() as f64 / pairs.len() as f64
}

fn write_bin(path: &str, params: &[Vec<f64>]) {
    let mut bytes = Vec::new();
    bytes.extend((params.len() as f64).to_le_bytes());
    for p in params {
        bytes.extend((p.len() as f64).to_le_bytes());
        for v in p {
            bytes.extend(v.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

fn read_bin(path: &str) -> Vec<Vec<f64>> {
    let bytes = std::fs::read(path).expect("weights file");
    let v: Vec<f64> = bytes.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut at = 1;
    (0..v[0] as usize)
        .map(|_| {
            let n = v[at] as usize;
            at += 1 + n;
            v[at - n..at].to_vec()
        })
        .collect()
}

fn seeds() -> Vec<u64> {
    let s = std::env::var("GRP_SEEDS").unwrap_or_else(|_| "1-3".into());
    match s.split_once('-') {
        Some((a, b)) => (a.parse().unwrap()..=b.parse().unwrap()).collect(),
        None => s.split(',').filter_map(|v| v.parse().ok()).collect(),
    }
}

fn train(cfg: &Cfg) {
    let tag = std::env::var("GRP_TAG").unwrap_or_default();
    let steps: usize = env_or("GRP_STEPS", 3000);
    let batch: usize = env_or("GRP_BATCH", 16);
    let max_len: usize = env_or("GRP_MAXLEN", 7);
    let min_len: usize = env_or("GRP_MINLEN", 1);
    let lr: f64 = env_or("GRP_LR", 0.003);
    let decay: f64 = env_or("GRP_DECAY", 1.0);
    let curr: f64 = env_or("GRP_CURR", 0.0);
    let log: usize = env_or("GRP_LOG", 1000);
    let evals: Vec<usize> = std::env::var("GRP_EVAL")
        .unwrap_or_else(|_| "16,64,256,1024".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let (beta1, beta2) = (0.9f64, 0.999f64);
    let seq = max_len + 2;
    let seeds = seeds();

    let init = cfg.init(seeds[0]);
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    let rt = Runtime::cuda().expect("needs CUDA");
    let step = lm_train(&cfg.dims(batch, seq), beta1, beta2, 1e-8);
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, msk, hyper) = (input(&prog, lm.tokens), input(&prog, lm.targets), input(&prog, lm.mask), input(&prog, step.hyper));
    let n = step.states.len();
    let swaps: Vec<(TensorId, TensorId)> = step
        .states
        .iter()
        .enumerate()
        .flat_map(|(i, s)| [(s.p, couts[1 + i]), (s.m, couts[1 + n + i]), (s.v, couts[1 + 2 * n + i])])
        .map(|(src, new)| (input(&prog, src), new))
        .collect();
    let mut evaluators: Vec<Option<Evaluator>> = Vec::new();
    // snapping is switched on after this fraction of the steps (0 = from the start)
    let snap_from: f64 = env_or("GRP_SNAP_FROM", 0.0);
    let gate = lm.gate.map(|t| input(&prog, t));
    // the relation penalty is switched on after this fraction of the steps
    let rel_from: f64 = env_or("GRP_REL_FROM", 0.0);
    let rel_lambda: f64 = env_or("GRP_REL", 0.0);
    let rel_w = lm.rel_w.map(|t| input(&prog, t));
    // GRP_INIT=<path with {seed}>: start from stored weights; GRP_TRAIN_ONLY=head|rest: the other weights stay
    let init_path = std::env::var("GRP_INIT").ok();
    let only = std::env::var("GRP_TRAIN_ONLY").unwrap_or_default();
    let n_w = step.states.len();
    let frozen = |i: usize| match only.as_str() {
        "head" => i + 2 < n_w,
        "rest" => i < 3,
        _ => false,
    };
    let swaps: Vec<(TensorId, TensorId)> = swaps.into_iter().enumerate().filter(|(j, _)| !(j % 3 == 0 && frozen(j / 3))).map(|(_, s)| s).collect();

    for &seed in &seeds {
        let init = match &init_path {
            Some(p) => read_bin(&p.replace("{seed}", &seed.to_string())),
            None => cfg.init(seed),
        };
        for (s, p) in step.states.iter().zip(&init) {
            prog.write(&rt, input(&prog, s.p), &to_f32(p));
            let zeros = vec![0.0f32; p.len()];
            prog.write(&rt, input(&prog, s.m), &zeros);
            prog.write(&rt, input(&prog, s.v), &zeros);
        }
        let mut rng = Rng::new(900 + seed);
        let t0 = Instant::now();
        let mut running = 0.0f64;
        let mut last_loss = f64::NAN;
        let (mut x, mut y, mut w) = (vec![0.0f32; batch * seq], vec![0.0f32; batch * seq], vec![0.0f32; batch * seq]);
        let rel_pairs = env_or("GRP_REL", 0.0f64) > 0.0;
        let mut pair_miss = 0usize;
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let lr_t = lr * (decay + (1.0 - decay) * cos);
            // curriculum: the longest word grows linearly over the first `curr` of training
            let cap_len = if curr > 0.0 {
                let frac = (s as f64 / (curr * steps as f64)).min(1.0);
                (2.0 + frac * (max_len as f64 - 2.0)).round() as usize
            } else {
                max_len
            };
            x.fill(0.0);
            y.fill(0.0);
            w.fill(0.0);
            let mut first: Vec<(usize, usize)> = Vec::new();
            for b in 0..batch {
                let span = cap_len.max(min_len) - min_len.min(cap_len) + 1;
                let mut len = min_len.min(cap_len) + ((rng.next_u64() >> 33) as usize % span);
                let (mut toks, mut label) = make_sn_seq(&mut rng, cfg.n, &cfg.gens, len);
                if rel_pairs {
                    if b < batch / 2 {
                        first.push((len, label));
                    } else {
                        // a second random word with the label of row b − batch/2 (found by its label only)
                        let (l0, want) = first[b - batch / 2];
                        for _ in 0..2000 {
                            if label == want {
                                break;
                            }
                            // same parity of length, else the label cannot match
                            let half = (cap_len - (l0 % 2)) / 2;
                            len = (l0 % 2) + 2 * ((rng.next_u64() >> 33) as usize % (half + 1));
                            if len < min_len.min(cap_len) {
                                continue;
                            }
                            (toks, label) = make_sn_seq(&mut rng, cfg.n, &cfg.gens, len);
                        }
                        if label != want {
                            pair_miss += 1;
                        }
                    }
                }
                for (i, t) in toks.iter().enumerate() {
                    x[b * seq + i] = *t as f32;
                }
                y[b * seq + len + 1] = label as f32;
                w[b * seq + len + 1] = 1.0;
            }
            prog.write(&rt, tok, &x);
            prog.write(&rt, tgt, &y);
            prog.write(&rt, msk, &w);
            if let Some(rw) = rel_w {
                if s == 0 || s == (rel_from * steps as f64) as usize {
                    prog.write(&rt, rw, &[if s as f64 >= rel_from * steps as f64 { rel_lambda as f32 } else { 0.0 }]);
                }
            }
            if let Some(gt) = gate {
                if s == 0 || s == (snap_from * steps as f64) as usize {
                    prog.write(&rt, gt, &[if s as f64 >= snap_from * steps as f64 { 1.0 } else { 0.0 }]);
                }
            }
            let t = s as i32 + 1;
            prog.write(&rt, hyper, &[(1.0 - beta1.powi(t)) as f32, (1.0 - beta2.powi(t)) as f32, lr_t as f32]);
            prog.run(&rt);
            if (s + 1) % 20 == 0 || s + 1 == steps {
                running += prog.read(&rt, couts[0])[0] as f64 / batch as f64;
            }
            for &(old, new) in &swaps {
                prog.swap(old, new);
            }
            if (s + 1) % log == 0 {
                last_loss = running / (log / 20) as f64;
                println!("seed {seed} step {} loss {:.4} elapsed {:.0}s pair_miss {pair_miss}", s + 1, last_loss, t0.elapsed().as_secs_f64());
                running = 0.0;
            }
        }
        rt.sync();
        let train_seconds = t0.elapsed().as_secs_f64();
        let params: Vec<Vec<f64>> = step.states.iter().map(|s| to_f64(&prog.read(&rt, input(&prog, s.p)))).collect();
        write_bin(&format!("{OUT}/grp_{tag}_{seed}.bin"), &params);

        let mut lens = vec![max_len];
        lens.extend(&evals);
        let mut cols: Vec<(String, f64)> = vec![("final_loss".into(), last_loss)];
        let mut detail = String::new();
        let mut dead = false;
        for (i, &len) in lens.iter().enumerate() {
            if dead {
                // far below the bar at a shorter length: not evaluated at this one
                continue;
            }
            if evaluators.len() <= i {
                evaluators.resize_with(i + 1, || None);
            }
            let ev = evaluators[i].get_or_insert_with(|| Evaluator::new(&rt, cfg, &params, len));
            let count = eval_count(ev.len);
            let pairs = ev.run(&rt, cfg, &params, count, if i == 0 { 40 } else { 41 + ev.len as u64 });
            let a = acc(&pairs);
            cols.push((if i == 0 { "in_dist".into() } else { format!("length_{}", ev.len) }, a));
            dead = i > 0 && a < env_or("GRP_CASCADE", 20.0);
            if ev.len >= 256 && a < 99.0 {
                // how the failures look: distinct predictions, and how many labels map to one prediction each
                let mut preds: Vec<usize> = pairs.iter().map(|p| p.1).collect();
                preds.sort();
                preds.dedup();
                let mut map = std::collections::HashMap::new();
                let mut consistent = true;
                for (l, p) in &pairs {
                    if *map.entry(*l).or_insert(*p) != *p {
                        consistent = false;
                    }
                }
                detail += &format!(
                    " [len {}: {} distinct preds over {} labels, label->pred a function: {consistent}]",
                    ev.len,
                    preds.len(),
                    map.len()
                );
            }
        }
        cols.push(("steps_per_second".into(), steps as f64 / train_seconds));
        let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.4}")).collect();
        let row = format!(
            "{{\"group\": \"S{}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"params\": {n_params}, \"seed\": {seed}, \"steps\": {steps}, {}}}",
            cfg.n,
            cfg.model,
            cfg.dim,
            cols_s.join(", ")
        );
        println!("{row}{detail}");
        std::fs::write(format!("{OUT}/grp_{tag}_{seed}.json"), row + "\n").unwrap();
    }
}

// ─── host-side frame decoding (f64) ─────────────────────────────────────────

type Mat = Vec<f64>;

fn matmul(a: &[f64], b: &[f64], n: usize) -> Mat {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            if x != 0.0 {
                for j in 0..n {
                    c[i * n + j] += x * b[k * n + j];
                }
            }
        }
    }
    c
}

fn matmul32(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; n * n];
    for i in 0..n {
        for k in 0..n {
            let x = a[i * n + k];
            for j in 0..n {
                c[i * n + j] += x * b[k * n + j];
            }
        }
    }
    c
}

fn ident(n: usize) -> Mat {
    (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect()
}

fn fro(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

/// Per-token rotor of the first block (fiber 0): `(matrix, ω, φ)`.
fn token_rotors(cfg: &Cfg, params: &[Vec<f64>]) -> Vec<(Mat, f64, f64)> {
    let d = cfg.dim;
    let n = d / cfg.fibers;
    let (emb, cu, cv) = (&params[0], &params[1], &params[2]);
    let crow = if cfg.spinor > 0 { cfg.fibers * cfg.spinor } else { d };
    (0..cfg.vocab)
        .map(|tok| {
            let mut psi = emb[tok * d..(tok + 1) * d].to_vec();
            for f in 0..cfg.fibers {
                let nn: f64 = psi[f * n..(f + 1) * n].iter().map(|v| v * v).sum::<f64>().sqrt();
                psi[f * n..(f + 1) * n].iter_mut().for_each(|v| *v /= (nn * nn + 1e-12).sqrt());
            }
            let k = if cfg.spinor > 0 { cfg.spinor } else { n };
            let lin = |w: &[f64]| -> Vec<f64> { (0..k).map(|r| (0..d).map(|c| w[r * d + c] * psi[c]).sum()).collect() };
            assert_eq!(cu.len(), crow * d);
            let (mut u, mut v) = (lin(cu), lin(cv));
            if ir::snap_plane() == "dn" {
                for x in [&mut u, &mut v] {
                    let mut idx: Vec<usize> = (0..x.len()).collect();
                    idx.sort_by(|&a, &b| x[b].abs().partial_cmp(&x[a].abs()).unwrap());
                    let r: Vec<f64> = (0..x.len()).map(|i| if i == idx[0] || i == idx[1] { x[i].signum() } else { 0.0 }).collect();
                    *x = r;
                }
            }
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let w2 = (dot(&u, &u) * dot(&v, &v) - dot(&u, &v).powi(2)).max(0.0);
            let w = w2.sqrt();
            let mut phi = ir::phi_of(w);
            if ir::snap_angle() > 0 {
                let q = std::f64::consts::PI / ir::snap_angle() as f64;
                phi = (phi / q).round() * q;
            }
            let mat = if cfg.spinor > 0 {
                let gam = ir::spinor_bivectors(k);
                let (c, s) = ((phi / 2.0).cos(), (phi / 2.0).sin() / w.max(1e-12));
                let mut m = ident(n);
                m.iter_mut().for_each(|x| *x *= c);
                for a in 0..k {
                    for b in 0..k {
                        for i in 0..n * n {
                            m[i] += s * u[a] * v[b] * gam[(a * k + b) * n * n + i];
                        }
                    }
                }
                m
            } else {
                let mut bm = vec![0.0; n * n];
                for r in 0..n {
                    for c in 0..n {
                        bm[r * n + c] = u[r] * v[c] - v[r] * u[c];
                    }
                }
                let b2 = matmul(&bm, &bm, n);
                let (s1, s2) = (phi.sin() / w.max(1e-12), (1.0 - phi.cos()) / w2.max(1e-24));
                let mut m = ident(n);
                for i in 0..n * n {
                    m[i] += -s1 * bm[i] + s2 * b2[i];
                }
                m
            };
            (mat, w, phi)
        })
        .collect()
}

/// Unit bivector `(u vᵀ − v uᵀ)/ω` of a token's rotor `exp(−φ·B)`.
fn unit_bivector(cfg: &Cfg, params: &[Vec<f64>], tok: usize) -> Mat {
    let d = cfg.dim;
    let mut psi = params[0][tok * d..(tok + 1) * d].to_vec();
    let nn: f64 = psi.iter().map(|v| v * v).sum::<f64>().sqrt();
    psi.iter_mut().for_each(|v| *v /= nn);
    let lin = |w: &[f64]| -> Vec<f64> { (0..d).map(|r| (0..d).map(|c| w[r * d + c] * psi[c]).sum()).collect() };
    let (u, v) = (lin(&params[1]), lin(&params[2]));
    let mut b: Mat = (0..d * d).map(|i| u[i / d] * v[i % d] - v[i / d] * u[i % d]).collect();
    let w = (b.iter().map(|x| x * x).sum::<f64>() / 2.0).sqrt();
    b.iter_mut().for_each(|x| *x /= w);
    b
}

fn analyze(cfg: &Cfg, path: &str) {
    let params = read_bin(path);
    let n = cfg.dim / cfg.fibers;
    let rot = token_rotors(cfg, &params);
    let pi = std::f64::consts::PI;
    println!("token rotors (0 = BOS, 1..{} generators, last = QUERY):", cfg.gens.len());
    for (t, (_, w, phi)) in rot.iter().enumerate() {
        println!("  token {t}: omega {w:.5}  phi/pi {:.6}  (phi - pi = {:+.2e})", phi / pi, phi - pi);
    }
    let k = cfg.gens.len();
    {
        // the graph's frames (f64 interpreter) against the host product of these rotors
        let toks: Vec<usize> = vec![0, 1, 2, 1, 1, 2, k, 1, k + 1];
        let lm = lm_forward(&cfg.dims(1, toks.len()));
        let mut set = weights_of(&lm, &params);
        set.push((lm.tokens, toks.iter().map(|&t| t as f64).collect()));
        let inputs = inputs_of(&lm.graph, &set);
        let got = lm.graph.eval(&inputs, &[lm.frames.unwrap()]);
        let mut f = ident(n);
        for &t in &toks {
            f = matmul(&rot[t].0, &f, n);
        }
        let at = (toks.len() - 1) * cfg.fibers * n * n;
        println!("graph frames vs host rotors (word of {}): max abs diff {:.2e}", toks.len(), got[0][at..at + n * n].iter().zip(&f).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
        if cfg.spinor > 0 {
            let gam = ir::spinor_gammas(cfg.spinor);
            let mut worst = 0.0f64;
            for a in 0..cfg.spinor {
                for b in 0..cfg.spinor {
                    let (ab, ba) = (matmul(&gam[a], &gam[b], n), matmul(&gam[b], &gam[a], n));
                    for i in 0..n * n {
                        let want = if a == b && i / n == i % n { -2.0 } else { 0.0 };
                        worst = worst.max((ab[i] + ba[i] - want).abs());
                    }
                }
            }
            println!("gamma matrices: max |g_a g_b + g_b g_a + 2 delta| = {worst:.1e}");
        }
    }
    let u = |g: usize| &rot[1 + g].0;
    let id = ident(n);
    // spinor frames are a projective representation: relations hold up to a sign
    let rel = |m: &Mat| -> f64 {
        let neg: Mat = m.iter().map(|x| -x).collect();
        if cfg.spinor > 0 { fro(m, &id).min(fro(&neg, &id)) } else { fro(m, &id) }
    };
    for g in 0..k {
        println!("  |U{g}^2 - I| = {:.3e}", rel(&matmul(u(g), u(g), n)));
    }
    for g in 0..k.saturating_sub(1) {
        let ab = matmul(u(g), u(g + 1), n);
        let ab3 = matmul(&matmul(&ab, &ab, n), &ab, n);
        println!("  |(U{g} U{})^3 - I| = {:.3e}", g + 1, rel(&ab3));
    }
    for a in 0..k {
        for b in a + 2..k {
            let ab = matmul(u(a), u(b), n);
            let ab2 = matmul(&ab, &ab, n);
            println!("  |(U{a} U{b})^2 - I| = {:.3e}", rel(&ab2));
        }
    }
    // overlap of the generator planes: tr(P_a P_b), P = (I − U)/2 (a half turn's plane projector).
    // standard (+) sign: 1.25 adjacent, 1 apart; standard (x) R^2: 0.5 / 0; standard + private junk axis: 0.25 / 0
    if cfg.spinor == 0 {
        for a in 0..k {
            let row: Vec<String> = (0..k)
                .map(|b| {
                    let pa: Mat = (0..n * n).map(|i| 0.5 * (id[i] - u(a)[i])).collect();
                    let pb: Mat = (0..n * n).map(|i| 0.5 * (id[i] - u(b)[i])).collect();
                    let p = matmul(&pa, &pb, n);
                    format!("{:.3}", (0..n).map(|i| p[i * n + i]).sum::<f64>())
                })
                .collect();
            println!("  plane overlaps tr(P{a} P_b): {}", row.join(" "));
        }
    }
    // orders of the pair products, and the matrix group the generator rotors generate
    for a in 0..k {
        for b in a + 1..k {
            let ab = matmul(u(a), u(b), n);
            let mut p = ab.clone();
            let mut order = 0;
            for m in 1..=24 {
                if rel(&p) < 0.1 {
                    order = m;
                    break;
                }
                p = matmul(&p, &ab, n);
            }
            println!("  order of U{a} U{b}: {order} (0 = none up to 24)");
        }
    }
    {
        let tol = 0.15;
        let cap_elems = 4000;
        let mut elems: Vec<(Mat, Vec<usize>)> = vec![(id.clone(), (0..cfg.n).collect())];
        let mut well_defined = true;
        let mut head = 0;
        while head < elems.len() && elems.len() < cap_elems {
            let (m, st) = elems[head].clone();
            head += 1;
            for g in 0..k {
                let nm = matmul(u(g), &m, n);
                let mut nx = st.clone();
                apply(&mut nx, cfg.gens[g]);
                match elems.iter().find(|(e, _)| fro(e, &nm) < tol || (cfg.spinor > 0 && fro(e, &nm.iter().map(|x| -x).collect::<Vec<_>>()) < tol)) {
                    Some((_, p)) => well_defined &= *p == nx,
                    None => elems.push((nm, nx)),
                }
            }
        }
        println!(
            "matrix group generated by the generator rotors (tolerance {tol}): {}{} elements; frame -> permutation well defined: {well_defined}",
            elems.len(),
            if elems.len() >= cap_elems { "+ (stopped)" } else { "" }
        );
    }
    // canonical representative of every group element: the product along a shortest word (BFS)
    let mut reps: Vec<Option<Mat>> = vec![None; cfg.classes];
    let mut perms: Vec<Vec<usize>> = vec![Vec::new(); cfg.classes];
    let start: Vec<usize> = (0..cfg.n).collect();
    perms[perm_rank(&start)] = start.clone();
    reps[perm_rank(&start)] = Some(id.clone());
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some(st) = queue.pop_front() {
        let m = reps[perm_rank(&st)].clone().unwrap();
        for g in 0..k {
            let mut nx = st.clone();
            apply(&mut nx, cfg.gens[g]);
            let r = perm_rank(&nx);
            if reps[r].is_none() {
                reps[r] = Some(matmul(u(g), &m, n));
                perms[r] = nx.clone();
                queue.push_back(nx);
            }
        }
    }
    let reps: Vec<Mat> = reps.into_iter().map(|m| m.unwrap()).collect();
    let mut min_sep = f64::MAX;
    for a in 0..cfg.classes {
        for b in 0..a {
            min_sep = min_sep.min(fro(&reps[a], &reps[b]));
        }
    }
    println!("closest pair of class frames: {min_sep:.4} (Frobenius)");
    // which representation: multiplicities from characters, <chi, tr R> over the group
    let tr = |m: &Mat| (0..n).map(|i| m[i * n + i]).sum::<f64>();
    let sign = |p: &[usize]| -> f64 {
        let mut inv = 0;
        for i in 0..p.len() {
            for j in i + 1..p.len() {
                inv += (p[i] > p[j]) as usize;
            }
        }
        if inv % 2 == 0 { 1.0 } else { -1.0 }
    };
    let fix = |p: &[usize]| p.iter().enumerate().filter(|(i, v)| i == *v).count() as f64;
    let c = cfg.classes as f64;
    let mult = |chi: &dyn Fn(&[usize]) -> f64| (0..cfg.classes).map(|r| chi(&perms[r]) * tr(&reps[r])).sum::<f64>() / c;
    if cfg.spinor == 0 {
        let (mt, ms) = (mult(&|_| 1.0), mult(&|p| sign(p)));
        let (mstd, mstds) = (mult(&|p| fix(p) - 1.0), mult(&|p| sign(p) * (fix(p) - 1.0)));
        // S3: standard*sign is the standard representation again
        let mstds = if cfg.n == 3 { 0.0 } else { mstds };
        let rest = n as f64 - mt - ms - (cfg.n as f64 - 1.0) * (mstd + mstds);
        println!(
            "representation carried by the frames (dim {n}): trivial x{mt:.3}, sign x{ms:.3}, standard x{mstd:.3}, standard*sign x{mstds:.3}, other irreps: {rest:.3} dims"
        );
    } else {
        // the vector representation R(sigma) (x) R(sigma) contains what a bilinear readout sees
        let m2 = |chi: &dyn Fn(&[usize]) -> f64| (0..cfg.classes).map(|r| chi(&perms[r]) * tr(&reps[r]).powi(2)).sum::<f64>() / c;
        println!(
            "spinor (x) spinor (dim {}): trivial x{:.3}, sign x{:.3}, standard x{:.3}, standard*sign x{:.3}",
            n * n,
            m2(&|_| 1.0),
            m2(&|p| sign(p)),
            m2(&|p| fix(p) - 1.0),
            m2(&|p| sign(p) * (fix(p) - 1.0))
        );
    }
    println!("frame error along random words (200 words each; err = |F - R(sigma)|_F, sign-fixed for spinors):");
    println!("  len   mean_err   max_err   frame_decode_acc%   f32_vs_f64   |mean drift|   rms spread");
    let lens: Vec<usize> = std::env::var("GRP_ALENS").unwrap_or_else(|_| "16,64,256,1024,4096,16384".into()).split(',').filter_map(|v| v.parse().ok()).collect();
    for len in lens {
        let mut rng = Rng::new(41 + len as u64);
        let (mut sum, mut mx, mut ok, mut d32) = (0.0, 0.0f64, 0, 0.0f64);
        let words = 200;
        let mut drift = vec![0.0; n * n];
        let mut errs: Vec<Mat> = Vec::new();
        for _ in 0..words {
            let mut st: Vec<usize> = (0..cfg.n).collect();
            let mut f = id.clone();
            let mut f32m: Vec<f32> = id.iter().map(|&x| x as f32).collect();
            for _ in 0..len {
                let g = ((rng.next_u64() >> 33) as usize) % k;
                apply(&mut st, cfg.gens[g]);
                f = matmul(u(g), &f, n);
                let ug: Vec<f32> = u(g).iter().map(|&x| x as f32).collect();
                f32m = matmul32(&ug, &f32m, n);
            }
            let label = perm_rank(&st);
            let dist = |m: &Mat, r: &Mat| -> f64 {
                if cfg.spinor > 0 {
                    let neg: Mat = m.iter().map(|x| -x).collect();
                    fro(m, r).min(fro(&neg, r))
                } else {
                    fro(m, r)
                }
            };
            let e = dist(&f, &reps[label]);
            sum += e;
            mx = mx.max(e);
            let best = (0..cfg.classes).min_by(|&a, &b| dist(&f, &reps[a]).partial_cmp(&dist(&f, &reps[b])).unwrap()).unwrap();
            ok += (best == label) as usize;
            d32 = d32.max(fro(&f, &f32m.iter().map(|&x| x as f64).collect::<Vec<_>>()));
            // error generator E ≈ skew part of R(sigma)^T F
            let mut rt = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    rt[i * n + j] = reps[label][j * n + i];
                }
            }
            let mut m = matmul(&rt, &f, n);
            if cfg.spinor > 0 && (0..n).map(|i| m[i * n + i]).sum::<f64>() < 0.0 {
                m.iter_mut().for_each(|x| *x = -*x);
            }
            let e: Mat = (0..n * n).map(|i| 0.5 * (m[i] - m[(i % n) * n + i / n])).collect();
            for i in 0..n * n {
                drift[i] += e[i] / words as f64;
            }
            errs.push(e);
        }
        let dn = drift.iter().map(|x| x * x).sum::<f64>().sqrt();
        if len == 1024 && cfg.spinor == 0 {
            // theory: the per-token drift is the invariant (group-averaged) part of the mean
            // angle error, Pi(mean_g (phi_g − pi)·B_g), B_g the unit bivector of generator g
            let mut e = vec![0.0; n * n];
            for g in 0..k {
                let bh = unit_bivector(cfg, &params, 1 + g);
                let delta = rot[1 + g].2 - std::f64::consts::PI;
                for i in 0..n * n {
                    e[i] -= delta * bh[i] / k as f64;
                }
            }
            let mut avg = vec![0.0; n * n];
            for r in &reps {
                let mut rt = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        rt[i * n + j] = r[j * n + i];
                    }
                }
                let c = matmul(&matmul(&rt, &e, n), r, n);
                for i in 0..n * n {
                    avg[i] += c[i] / reps.len() as f64;
                }
            }
            let pn = avg.iter().map(|x| x * x).sum::<f64>().sqrt();
            let scaled: Mat = avg.iter().map(|x| x * len as f64).collect();
            println!(
                "    theory: invariant part of the mean angle error = {pn:.3e} per token; measured drift per token {:.3e}; |measured − L·theory|/|measured| = {:.3}",
                dn / len as f64,
                fro(&scaled, &drift) / dn.max(1e-300)
            );
        }
        if len == 64 {
            // is the drift an invariant (commuting) generator?
            let comm = (0..k)
                .map(|g| fro(&matmul(u(g), &drift, n), &matmul(&drift, u(g), n)))
                .fold(0.0, f64::max);
            println!("    drift at 64: |[drift, U_g]|/|drift| = {:.3e}; drift per token {:.3e}", comm / dn.max(1e-300), dn / 64.0);
        }
        let spread = (errs.iter().map(|e| fro(e, &drift).powi(2)).sum::<f64>() / words as f64).sqrt();
        println!(
            "  {len:<6} {:.4e}  {:.4e}  {:>6.1}  {:.2e}  {:.4e}  {:.4e}",
            sum / words as f64,
            mx,
            100.0 * ok as f64 / words as f64,
            d32,
            dn,
            spread
        );
    }
    // the readout vector: anchor and its orbit
    if cfg.spin() {
        let anchor = &params[8];
        let an: f64 = anchor.iter().map(|v| v * v).sum::<f64>().sqrt();
        let orbit: Vec<Vec<f64>> = reps.iter().map(|r| (0..n).map(|i| (0..n).map(|j| r[i * n + j] * anchor[j]).sum()).collect()).collect();
        let mut min_sep = f64::MAX;
        for a in 0..cfg.classes {
            for b in 0..a {
                min_sep = min_sep.min(fro(&orbit[a], &orbit[b]));
            }
        }
        println!("anchor norm {an:.4}; closest pair in the anchor orbit {min_sep:.4}");
        println!("log_beta {:?} log_alpha {:?}", params[4], params[5]);
        // pass-1 attention logits: salience·ψ_tok per token, and β·⟨ψ̄_query, ψ̄_j⟩ ranges
        let d = cfg.dim;
        let psi: Vec<Vec<f64>> = (0..cfg.vocab)
            .map(|t| {
                let e = &params[0][t * d..(t + 1) * d];
                let nn = (e.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
                e.iter().map(|v| v / nn).collect()
            })
            .collect();
        let sal: Vec<f64> = psi.iter().map(|p| p.iter().zip(&params[7]).map(|(a, b)| a * b).sum()).collect();
        println!("salience logit per token (BOS, generators.., QUERY): {sal:.3?}");
        let gram: Vec<String> = (0..cfg.vocab).map(|a| (0..cfg.vocab).map(|b| format!("{:.2}", psi[a].iter().zip(&psi[b]).map(|(x, y)| x * y).sum::<f64>())).collect::<Vec<_>>().join(" ")).collect();
        println!("token state overlaps: {}", gram.join(" | "));
        let sal: f64 = params[7].iter().map(|v| v * v).sum::<f64>().sqrt();
        println!("salience norm {sal:.4}");
    }
}

/// Inverse of a small `n×n` matrix (Gauss–Jordan with pivoting).
fn inverse(a: &[f64], n: usize) -> Mat {
    let mut m = a.to_vec();
    let mut inv = ident(n);
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| m[i * n + c].abs().partial_cmp(&m[j * n + c].abs()).unwrap()).unwrap();
        for j in 0..n {
            m.swap(c * n + j, piv * n + j);
            inv.swap(c * n + j, piv * n + j);
        }
        let d = m[c * n + c];
        for j in 0..n {
            m[c * n + j] /= d;
            inv[c * n + j] /= d;
        }
        for i in 0..n {
            if i != c {
                let f = m[i * n + c];
                for j in 0..n {
                    m[i * n + j] -= f * m[c * n + j];
                    inv[i * n + j] -= f * inv[c * n + j];
                }
            }
        }
    }
    inv
}

fn transpose(a: &[f64], n: usize) -> Mat {
    (0..n * n).map(|i| a[(i % n) * n + i / n]).collect()
}

/// `project <in.bin> <out.bin>`: POST-HOC, no training. The generator rotors are replaced by
/// those of the nearest exact representation of the group: class frames along shortest
/// words, then the averaging `R(σ) ← polar(mean_τ R(σ∘τ)·R(τ)ᵀ)` (uses the group's
/// multiplication table, i.e. knowledge of the task's group), and `conn_u`, `conn_v` get the
/// least-norm change that puts each generator's `u`, `v` into the −1 eigenplane of its `R`.
fn project(cfg: &Cfg, path: &str, out: &str) {
    let mut params = read_bin(path);
    let d = cfg.dim;
    let n = d;
    assert_eq!(cfg.fibers, 1);
    let rot = token_rotors(cfg, &params);
    let k = cfg.gens.len();
    let u = |g: usize| &rot[1 + g].0;
    let id = ident(n);
    let c = cfg.classes;
    let mut reps: Vec<Option<Mat>> = vec![None; c];
    let mut words: Vec<Vec<usize>> = vec![Vec::new(); c];
    let mut perms: Vec<Vec<usize>> = vec![Vec::new(); c];
    let start: Vec<usize> = (0..cfg.n).collect();
    perms[perm_rank(&start)] = start.clone();
    reps[perm_rank(&start)] = Some(id.clone());
    let mut queue = std::collections::VecDeque::from([start]);
    while let Some(st) = queue.pop_front() {
        let r0 = perm_rank(&st);
        let m = reps[r0].clone().unwrap();
        for g in 0..k {
            let mut nx = st.clone();
            apply(&mut nx, cfg.gens[g]);
            let r = perm_rank(&nx);
            if reps[r].is_none() {
                reps[r] = Some(matmul(u(g), &m, n));
                let mut w = words[r0].clone();
                w.push(g);
                words[r] = w;
                perms[r] = nx.clone();
                queue.push_back(nx);
            }
        }
    }
    let mut reps: Vec<Mat> = reps.into_iter().map(|m| m.unwrap()).collect();
    // prod[a][b] = element reached from a along b's word: R(prod) = R(b)·R(a)
    let prod: Vec<Vec<usize>> = (0..c)
        .map(|a| {
            (0..c)
                .map(|b| {
                    let mut st = perms[a].clone();
                    for &g in &words[b] {
                        apply(&mut st, cfg.gens[g]);
                    }
                    perm_rank(&st)
                })
                .collect()
        })
        .collect();
    let defect = |reps: &[Mat]| -> f64 {
        let mut worst = 0.0f64;
        for a in 0..c {
            for b in 0..c {
                worst = worst.max(fro(&reps[prod[a][b]], &matmul(&reps[b], &reps[a], n)));
            }
        }
        worst
    };
    println!("homomorphism defect before: {:.3e}", defect(&reps));
    for it in 0..12 {
        let mut next = Vec::with_capacity(c);
        for b in 0..c {
            // mean over a of R(b∘a)·R(a)ᵀ
            let mut avg = vec![0.0; n * n];
            for a in 0..c {
                let m = matmul(&reps[prod[a][b]], &transpose(&reps[a], n), n);
                for i in 0..n * n {
                    avg[i] += m[i] / c as f64;
                }
            }
            // orthogonal polar factor: X ← (X + X⁻ᵀ)/2
            for _ in 0..30 {
                let inv_t = transpose(&inverse(&avg, n), n);
                avg = (0..n * n).map(|i| 0.5 * (avg[i] + inv_t[i])).collect();
            }
            next.push(avg);
        }
        reps = next;
        let df = defect(&reps);
        println!("  averaging step {}: defect {:.3e}", it + 1, df);
        if df < 1e-12 {
            break;
        }
    }
    // new u, v of every generator token; least-norm change of conn_u, conn_v
    let psi: Vec<Vec<f64>> = (0..cfg.vocab)
        .map(|t| {
            let e = &params[0][t * d..(t + 1) * d];
            let nn = (e.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
            e.iter().map(|v| v / nn).collect()
        })
        .collect();
    let vsz = cfg.vocab;
    let gram: Mat = (0..vsz * vsz).map(|i| psi[i / vsz].iter().zip(&psi[i % vsz]).map(|(a, b)| a * b).sum()).collect();
    let gi = inverse(&gram, vsz);
    for w in [1usize, 2] {
        let mut delta = vec![vec![0.0; n]; vsz];
        for g in 0..k {
            let mut st: Vec<usize> = (0..cfg.n).collect();
            apply(&mut st, cfg.gens[g]);
            let r = &reps[perm_rank(&st)];
            let tr: f64 = (0..n).map(|i| r[i * n + i]).sum();
            let old: Vec<f64> = (0..n).map(|i| (0..d).map(|j| params[w][i * d + j] * psi[1 + g][j]).sum()).collect();
            // P = (I − R)/2
            let new: Vec<f64> = (0..n).map(|i| (0..n).map(|j| 0.5 * (id[i * n + j] - r[i * n + j]) * old[j]).sum()).collect();
            let ch: f64 = new.iter().zip(&old).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
            if w == 1 {
                println!("  generator {g}: −1 eigenspace dim {:.4}; |u change| {ch:.3e} of {:.3}", (n as f64 - tr) / 2.0, old.iter().map(|x| x * x).sum::<f64>().sqrt());
            }
            delta[1 + g] = new.iter().zip(&old).map(|(a, b)| a - b).collect();
        }
        // ΔW = Δ·G⁻¹·Ψᵀ
        for i in 0..n {
            for j in 0..d {
                let mut s = 0.0;
                for a in 0..vsz {
                    for b in 0..vsz {
                        s += delta[a][i] * gi[a * vsz + b] * psi[b][j];
                    }
                }
                params[w][i * d + j] += s;
            }
        }
    }
    let rot = token_rotors(cfg, &params);
    let mut worst = 0.0f64;
    for g in 0..k {
        let mut st: Vec<usize> = (0..cfg.n).collect();
        apply(&mut st, cfg.gens[g]);
        worst = worst.max(fro(&rot[1 + g].0, &reps[perm_rank(&st)]));
        println!("  generator {g}: omega {:.3} phi/pi {:.6}", rot[1 + g].1, rot[1 + g].2 / std::f64::consts::PI);
    }
    println!("new rotors vs exact representation: max {worst:.3e}");
    // stored as f32 on the GPU
    let params: Vec<Vec<f64>> = params.iter().map(|p| p.iter().map(|&v| v as f32 as f64).collect()).collect();
    write_bin(out, &params);
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "project") {
        return project(&cfg, &args[i + 1], &args[i + 2]);
    }
    if let Some(i) = args.iter().position(|a| a == "eval") {
        return eval_only(&cfg, args.get(i + 1).expect("eval <weights.bin>"));
    }
    match args.iter().position(|a| a == "analyze") {
        Some(i) => analyze(&cfg, args.get(i + 1).expect("analyze <weights.bin>")),
        None => train(&cfg),
    }
}
