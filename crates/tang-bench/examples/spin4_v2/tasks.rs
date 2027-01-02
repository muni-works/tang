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
//! `TASK=brk` real source code (`TASK_CORPUS`, vocab 256): at every closing bracket
//!            `)` `]` `}` the nesting depth it closes (0..15, counted from the window
//!            start, which is a top-level line). Held-out end of the file for tests.
//! `TASK=dyk` made-up bracket stream (vocab 256): filler letters and `(` `)`; target at
//!            every `)` the depth it closes. Nothing to misread: only the count is tested.
//! Trained at length 64 with event probability `P` (writes/reads for `ff`,
//! resets otherwise; default 0.1); scored at 64, 256, 1024 with the same `P`
//! and at 1024 with `P/8` ("sparse": gaps longer than any training window).
//! Accuracy counts a position as right when the target's probability is
//! above 1/2 (so the target is the arg-max).
use std::time::Instant;

use super::*;

pub struct Sample {
    x: Vec<f32>,
    y: Vec<f32>,
    m: Vec<f32>,
    /// `brk`: bytes back to the bracket a closer matches (0: none in the window)
    d: Vec<u32>,
    /// `brk`: the depth itself (the target is `depth % TASK_MOD` when that is set)
    k: Vec<u8>,
}

fn unif(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn pick(rng: &mut Rng, n: u64) -> usize {
    ((rng.next_u64() >> 33) % n) as usize
}

thread_local! {
    /// Test sets of `brk` are drawn from the held-out end of the corpus.
    static HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `TASK_CORPUS`: Rust source bytes, the offsets of the lines that start
/// at bracket depth 0 with a non-blank first byte, and per byte whether it
/// is a bracket of the code (1 opens, 2 closes). Brackets inside strings,
/// char literals and comments are text, not structure: counted, they make
/// the depth drift for the rest of the file.
fn corpus() -> &'static (Vec<u8>, Vec<usize>, Vec<u8>) {
    static C: std::sync::OnceLock<(Vec<u8>, Vec<usize>, Vec<u8>)> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        let code = std::fs::read(std::env::var("TASK_CORPUS").expect("TASK=brk needs TASK_CORPUS")).unwrap();
        let n = code.len();
        let mut kind = vec![0u8; n];
        let mut i = 0;
        while i < n {
            let c = code[i];
            let next = code.get(i + 1).copied().unwrap_or(0);
            match c {
                b'/' if next == b'/' => {
                    while i < n && code[i] != b'\n' {
                        i += 1;
                    }
                }
                b'/' if next == b'*' => {
                    let mut deep = 1;
                    i += 2;
                    while i < n && deep > 0 {
                        if code[i] == b'/' && code.get(i + 1) == Some(&b'*') {
                            deep += 1;
                            i += 2;
                        } else if code[i] == b'*' && code.get(i + 1) == Some(&b'/') {
                            deep -= 1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                }
                b'"' => {
                    // a raw string ends at the quote followed by its hashes
                    let mut h = 0;
                    while i > h && code[i - 1 - h] == b'#' {
                        h += 1;
                    }
                    let raw = i > h && code[i - 1 - h] == b'r';
                    i += 1;
                    while i < n {
                        if !raw && code[i] == b'\\' {
                            i += 2;
                        } else if code[i] == b'"' && (!raw || code[i + 1..].iter().take(h).filter(|&&x| x == b'#').count() == h) {
                            i += 1;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                }
                b'\'' => {
                    // 'x' or an escape is a char literal; otherwise a lifetime
                    if next == b'\\' {
                        i += 3;
                        while i < n && code[i] != b'\'' && code[i] != b'\n' {
                            i += 1;
                        }
                        i += 1;
                    } else if code.get(i + 2) == Some(&b'\'') {
                        i += 3;
                    } else {
                        i += 1;
                    }
                }
                b'(' | b'[' | b'{' => {
                    kind[i] = 1;
                    i += 1;
                }
                b')' | b']' | b'}' => {
                    kind[i] = 2;
                    i += 1;
                }
                _ => i += 1,
            }
        }
        let (mut starts, mut depth) = (Vec::new(), 0i32);
        for (i, &c) in code.iter().enumerate() {
            if depth == 0 && (i == 0 || code[i - 1] == b'\n') && !c.is_ascii_whitespace() {
                starts.push(i);
            }
            match kind[i] {
                1 => depth += 1,
                2 => depth = (depth - 1).max(0),
                _ => {}
            }
        }
        let cut = starts.partition_point(|&s| s < n / 10 * 9);
        println!("corpus: {n} bytes, {} top-level lines ({} held out), {} closing brackets", starts.len(), starts.len() - cut, kind.iter().filter(|&&k| k == 2).count());
        (code, starts, kind)
    })
}

const S3: [[usize; 3]; 6] = [[0, 1, 2], [1, 0, 2], [0, 2, 1], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

fn sample(task: &str, rng: &mut Rng, len: usize, p: f64) -> Sample {
    let (mut x, mut y, mut m) = (vec![0.0f32; len], vec![0.0f32; len], vec![0.0f32; len]);
    let mut d = vec![0u32; len];
    let mut k = Vec::new();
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
        "brk" => {
            // real source code: at every closing bracket, the nesting depth it closes
            let (code, starts, kind) = corpus();
            let held = HELD.with(|h| h.get());
            // windows start at a top-level line; the last tenth of the file is held out
            let cut = starts.partition_point(|&s| s < code.len() / 10 * 9);
            let (lo, hi) = if held { (cut, starts.len()) } else { (0, cut) };
            let at = loop {
                let s = starts[lo + pick(rng, (hi - lo) as u64)];
                if s + len <= code.len() {
                    break s;
                }
            };
            // `TASK_MOD = k`: the target is depth mod k, so long windows have no unseen class;
            // `TASK_DEEP = g`: a bracket at depth d weighs g^(d-1) in the loss (rare deep levels up)
            let (modk, deep): (i32, f32) = (env_or("TASK_MOD", 0), env_or("TASK_DEEP", 1.0));
            k = vec![0u8; len];
            let mut depth = 0i32;
            let mut open = Vec::new();
            for i in 0..len {
                x[i] = code[at + i] as f32;
                match kind[at + i] {
                    1 => {
                        depth += 1;
                        open.push(i);
                    }
                    2 => {
                        let c = depth.clamp(0, 15);
                        k[i] = c as u8;
                        y[i] = if modk > 0 { c % modk } else { c } as f32;
                        m[i] = deep.powi((c - 1).clamp(0, 5));
                        d[i] = open.pop().map_or(0, |o| (i - o) as u32);
                        depth = (depth - 1).max(0);
                    }
                    _ => {}
                }
            }
        }
        "dyk" => {
            // made-up bracket stream: lowercase filler, a bracket with probability `p`;
            // it opens with probability (cap - depth) / cap, so every depth up to the
            // cap (`TASK_CAP`, 6) is common at any length. Target at a closer as in `brk`.
            let (modk, cap): (i32, i32) = (env_or("TASK_MOD", 0), env_or("TASK_CAP", 6));
            k = vec![0u8; len];
            let mut depth = 0i32;
            let mut open = Vec::new();
            for i in 0..len {
                if unif(rng) >= p {
                    x[i] = (b'a' + pick(rng, 26) as u8) as f32;
                } else if unif(rng) * (cap as f64) < (cap - depth) as f64 {
                    x[i] = b'(' as f32;
                    depth += 1;
                    open.push(i);
                } else {
                    x[i] = b')' as f32;
                    k[i] = depth as u8;
                    y[i] = if modk > 0 { depth % modk } else { depth } as f32;
                    m[i] = 1.0;
                    d[i] = open.pop().map_or(0, |o| (i - o) as u32);
                    depth -= 1;
                }
            }
        }
        _ => panic!("TASK=ff|z5|s3|brk|dyk"),
    }
    if k.is_empty() {
        k = y.iter().map(|&v| v as u8).collect();
    }
    Sample { x, y, m, d, k }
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
            self.prog.write(rt, self.prog.input(input_index(&self.lm.graph, *t)), &p);
        }
    }

    /// (accuracy, mean nll, non-finite count) over the masked positions.
    fn score(&self, rt: &Runtime, set: &[Sample]) -> (f64, f64, usize) {
        let (b, t) = (self.batch, self.len);
        let (tok, tgt) = (
            self.prog.input(input_index(&self.lm.graph, self.lm.tokens)),
            self.prog.input(input_index(&self.lm.graph, self.lm.targets)),
        );
        let (mut right, mut total, mut sum, mut bad) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        // TASK_BREAK=1: (right, total) by target class, by log2 of the bytes back to the
        // matching bracket, and by eighth of the window
        let split = std::env::var_os("TASK_BREAK").is_some();
        let mut parts = [vec![(0u64, 0u64); 16], vec![(0u64, 0u64); 16], vec![(0u64, 0u64); 8]];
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
                for k in 0..t {
                    if s.m[k] == 0.0 {
                        continue;
                    }
                    let v = nll[i * t + k] as f64;
                    total += 1.0;
                    if !v.is_finite() {
                        bad += 1;
                        continue;
                    }
                    sum += v;
                    let ok = v < std::f64::consts::LN_2;
                    if ok {
                        right += 1.0;
                    }
                    if split {
                        let dist = s.d[k];
                        let at = [
                            (s.k[k] as usize).min(15),
                            if dist == 0 { 15 } else { (dist.ilog2() as usize).min(14) },
                            k * 8 / t,
                        ];
                        for (p, a) in parts.iter_mut().zip(at) {
                            p[a].0 += ok as u64;
                            p[a].1 += 1;
                        }
                    }
                }
            }
        }
        if split {
            for (name, p) in ["class", "log2 back", "eighth"].iter().zip(&parts) {
                let row: Vec<String> = p
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.1 > 0)
                    .map(|(i, c)| format!("{i}: {:.3} ({})", c.0 as f64 / c.1 as f64, c.1))
                    .collect();
                println!("split len {t} by {name}: {}", row.join(", "));
            }
        }
        (right / total.max(1.0), sum / total.max(1.0), bad)
    }
}

pub fn run_task(mut cfg: Cfg) {
    std::env::set_var("LM_MASK", "1");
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

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("task {task} params {n_params}");
    let rt = cuda();
    let (tpasses, per_window) = cfg.train_passes();
    let step = lm_train(&cfg.dims(batch, ctx, tpasses, per_window), beta1, beta2, 1e-8);
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, msk, hyper) = (
        input(&prog, lm.tokens),
        input(&prog, lm.targets),
        input(&prog, lm.mask.unwrap()),
        input(&prog, step.hyper),
    );
    let count_in = lm.pass_count.map(|t| input(&prog, t));
    let mut stop = vec![0.0f32; batch];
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
    // `TASK_EVAL_BATCH = a,b,c`: batch of the three test programs (a big
    // model at 16x the length does not fit beside other jobs at 64, 16, 4)
    let eb: Vec<usize> = std::env::var("TASK_EVAL_BATCH")
        .unwrap_or_else(|_| "64,16,4".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    // `TASK_MULTS = 1,4,16`: test lengths as multiples of the training
    // length; the last one also gets a set with 8x fewer events
    let mults: Vec<usize> = std::env::var("TASK_MULTS")
        .unwrap_or_else(|_| "1,4,16".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let mut sets: Vec<(String, usize, f64, usize, usize)> = mults
        .iter()
        .enumerate()
        .map(|(i, &m)| {
            let name = if m == 1 { "in".to_string() } else { format!("x{m}") };
            let k = if m == 1 { 256 } else { (256 / m).clamp(8, 64) };
            (name, m * ctx, p, k, eb[i.min(eb.len() - 1)])
        })
        .collect();
    let (name, len, _, k, b) = sets.last().unwrap().clone();
    sets.push((format!("{name}sparse"), len, p / 8.0, k, b));
    // `TASK_EVAL_WINDOWS = 0,32`: score every set again with attention cut
    // to the last w positions (`LM_WINDOW` for spin, `LM_BAND` for rope)
    let windows: Vec<usize> = std::env::var("TASK_EVAL_WINDOWS")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    HELD.with(|h| h.set(true));
    let tests: Vec<Vec<Sample>> = sets
        .iter()
        .enumerate()
        .map(|(i, (_, len, pp, k, _))| {
            let mut rng = Rng::new(5000 + i as u64);
            (0..*k).map(|_| sample(&task, &mut rng, *len, *pp)).collect()
        })
        .collect();
    HELD.with(|h| h.set(false));

    for &seed in &seeds {
        cfg.seed = seed;
        let mut init = cfg.init();
        if let Ok(path) = std::env::var("LM_LOAD") {
            // `LM_SAVE`'s file of this seed
            let bytes = std::fs::read(format!("{path}_{seed}")).unwrap();
            let mut vals = bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64);
            init = init.iter().map(|v| vals.by_ref().take(v.len()).collect()).collect();
        }
        // a swap exchanges buffers: fresh program state per seed by rewriting all
        for (s, p0) in step.states.iter().zip(&init) {
            let p0: Vec<f32> = p0.iter().map(|&v| v as f32).collect();
            let zero = vec![0.0f32; p0.len()];
            prog.write(&rt, input(&prog, s.p), &p0);
            prog.write(&rt, input(&prog, s.m), &zero);
            prog.write(&rt, input(&prog, s.v), &zero);
        }
        let mut rng = Rng::new(900 + seed);
        let mut count_rng = Rng::new(7700 + seed);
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
                let smp = sample(&task, &mut rng, ctx, p);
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
            if let Some(count_in) = count_in {
                // its own generator: the data order is the same for every model
                for v in stop.iter_mut() {
                    let r = count_rng.next_u64() >> 33;
                    *v = if v2_pre() > 0 {
                        (r % (v2_pre() as u64 + 1)) as f32
                    } else {
                        (1 + r % tpasses.max(1) as u64) as f32
                    };
                }
                prog.write(&rt, count_in, &stop);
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
        if let Ok(path) = std::env::var("LM_SAVE") {
            // weights as little-endian f32, in `cfg.init()` order
            let bytes: Vec<u8> = params.iter().flatten().flat_map(|v| (*v as f32).to_le_bytes()).collect();
            std::fs::write(format!("{path}_{seed}"), bytes).unwrap();
        }
        let last = if last.is_nan() { -1.0 } else { last };
        let base = (std::env::var("LM_WINDOW").ok(), std::env::var("LM_BAND").ok());
        let mut cols = Vec::new();
        for &w in &windows {
            if w > 0 {
                std::env::set_var("LM_WINDOW", w.to_string());
                std::env::set_var("LM_BAND", w.to_string());
            }
            let suffix = if w > 0 { format!("_w{w}") } else { String::new() };
            // one test program at a time: the long ones do not fit side by side
            let mut ev: Option<Evaler> = None;
            for (i, (name, len, _, _, eb)) in sets.iter().enumerate() {
                if ev.as_ref().map_or(true, |e| e.len != *len) {
                    drop(ev.take());
                    ev = Some(Evaler::new(&rt, &cfg, &params, *eb, *len));
                }
                let e = ev.as_ref().unwrap();
                e.load(&rt, &params);
                let (acc, nll, bad) = e.score(&rt, &tests[i]);
                println!("seed {seed} {name}{suffix} acc {acc:.4}");
                cols.push(format!(
                    "\"{name}{suffix}_acc\": {acc:.4}, \"{name}{suffix}_nll\": {nll:.4}, \"{name}{suffix}_nonfinite\": {bad}"
                ));
            }
            for (k, v) in [("LM_WINDOW", &base.0), ("LM_BAND", &base.1)] {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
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
            format!(
                "{}/task_{task}_{tag}_{seed}.json",
                std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/v2".into())
            ),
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
    std::env::set_var("LM_MASK", "1");
    // finite differences cannot see a detach: check the fixed-round graph
    // (`LM_CHECK_PRE=1` keeps the detached pre-loops and skips that part)
    let with_pre = std::env::var("LM_CHECK_PRE").is_ok();
    if !with_pre {
        std::env::remove_var("LM_PRE");
    }
    let (batch, ctx) = (2usize, 12usize);
    let mut noise = Rng::new(4242);
    let mut params = cfg.init();
    for v in params.iter_mut().flatten() {
        *v += 0.3 * noise.normal();
    }
    let (passes, per_window) = if with_pre { cfg.train_passes() } else { (cfg.passes, false) };
    let step = lm_train(&cfg.dims(batch, ctx, passes, per_window), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let mut rng = Rng::new(7);
    let v = vocab() as u64;
    let x: Vec<f64> = (0..batch * ctx).map(|_| pick(&mut rng, v) as f64).collect();
    let y: Vec<f64> = (0..batch * ctx).map(|_| pick(&mut rng, v) as f64).collect();
    let inputs_for = |params: &[Vec<f64>]| {
        let mut set = weights_of(lm, params);
        set.push((lm.tokens, x.clone()));
        set.push((lm.targets, y.clone()));
        set.push((lm.mask.unwrap(), vec![1.0; batch * ctx]));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        if let Some(count) = lm.pass_count {
            // window 0 runs every pre-loop, the others one
            let pre: f64 = std::env::var("LM_PRE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            set.push((count, (0..batch).map(|i| if i == 0 { pre } else { 1.0 }).collect()));
        }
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
        if with_pre {
            break;
        }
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
