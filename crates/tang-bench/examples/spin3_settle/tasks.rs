//! Synthetic tasks (`spin3_settle task`, `TASK=close|anc2|hop|chain`), generated
//! on the fly; ground truth is computed by the generator.
//!
//! - `close` / `anc2`: the bracket tasks of round 1 (Dyck streams, `K` bracket
//!   types, tokens `0..K` open, `K..2K` close, depth `0..=maxdepth`).
//!   `close`: at every position whose next token is a closing bracket, predict
//!   it. `anc2`: at depth >= 2, name the bracket enclosing the innermost open one.
//!   Buckets: 1 = depth within training, 2 = deeper.
//! - `hop` (k-hop pointer chasing, k in unary): 12 symbols (tokens 0..11),
//!   `HOP` = 12, `PAD` = 13, one token per pair `(a, b)` = `14 + 12a + b`
//!   (vocab 158), window of 29 tokens:
//!   `PAD… | m pair tokens (a, f(a)) in random order | x | HOP × kq`.
//!   `f` is a uniformly random permutation of `m` randomly chosen symbols
//!   (`HOP_FUNC=1`: a uniformly random function instead), `x` one of them.
//!   The target at the j-th `HOP` token is `f^j(x)`; bucket = j. Training:
//!   `m` uniform in `HOP_M_LO..=HOP_M_HI` (4..=8), `kq = 16`, loss only on
//!   `j <= HOP_KSUP` (4). Tests: `m8`, `m10`, `m12` (kq = 16) and `kq1..kq8` (m = 8).
//! - `chain` (variable resolution): 16 variables (tokens 0..15), 8 constants
//!   (tokens 16..23), window of 36 tokens: the 16 assignments `(v, rhs)` in
//!   random order, then 4 distinct query variables. Each variable is assigned
//!   a constant or another variable (no cycles; built in a random order: the
//!   first is a constant; each later one is a constant with probability
//!   `p_const`, else it refers to an earlier variable whose chain is shorter
//!   than `maxhops` — the previous one with probability `p_chain`, else a
//!   uniform eligible one). Target at a query token: the constant its chain
//!   ends in; bucket = number of look-ups (1 = assigned a constant directly).
//!   Training: `maxhops = CHAIN_TRAIN` (4), `p_const` 0.3, `p_chain` 0.5.
//!   Tests: `in` (training generator), `h1, h2, h4, h8, h16` (`maxhops`,
//!   `p_const` 0.1 (0.05 for h16), `p_chain` 0.85 (0.9)).
//!
//! `LM_*` model settings, `LM_SEEDS=1,2,3`, `LM_STEPS`, `LM_BATCH`, `LM_LR`,
//! `LM_TAG`, `LM_PASS_EVAL` (repeat counts to score at), `LM_HALT_EPS`
//! (torque thresholds, settling core only). Appends one JSON line per seed to
//! `$LM_OUT/task_<task>_<tag>.jsonl`. Accuracy is the arg-max of the logits
//! read back from the CUDA forward program.
use super::*;

const K: usize = 4;
const TRAIN_DEPTH: usize = 6;
const TRAIN_LEN: usize = 64;

struct Sample {
    x: Vec<f32>,
    y: Vec<f32>,
    /// loss weight in training
    m: Vec<f32>,
    /// difficulty bucket of each scored position (0 = not scored)
    bucket: Vec<u8>,
    /// per position: the answer after 1, 2, ... look-ups (empty: `y` at every round)
    path: Vec<Vec<f32>>,
}

fn unif(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 33) as f64 / (1u64 << 31) as f64
}

fn below(rng: &mut Rng, n: usize) -> usize {
    ((rng.next_u64() >> 33) % n as u64) as usize
}

fn shuffle(rng: &mut Rng, v: &mut [usize]) {
    for i in (1..v.len()).rev() {
        v.swap(i, below(rng, i + 1));
    }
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
        bucket: vec![0; len],
        path: vec![Vec::new(); len],
    };
    for i in 0..len {
        let (depth, second) = state[i];
        if anc {
            if depth >= 2 {
                s.y[i] = second as f32;
                s.m[i] = 1.0;
                s.bucket[i] = 1 + (depth > TRAIN_DEPTH) as u8;
            }
        } else if toks[i + 1] >= K {
            s.y[i] = toks[i + 1] as f32;
            s.m[i] = 1.0;
            s.bucket[i] = 1 + (depth > TRAIN_DEPTH) as u8;
        }
    }
    s
}

const HOP_S: usize = 12;
const HOP_KQ: usize = 16;
const HOP_LEN: usize = HOP_S + 1 + HOP_KQ;
const HOP_VOCAB: usize = HOP_S + 2 + HOP_S * HOP_S;

fn sample_hop(rng: &mut Rng, m_lo: usize, m_hi: usize, kq: usize, ksup: usize, func: bool) -> Sample {
    let (hop, pad) = (HOP_S as f32, HOP_S as f32 + 1.0);
    let m = m_lo + below(rng, m_hi - m_lo + 1);
    let mut syms: Vec<usize> = (0..HOP_S).collect();
    shuffle(rng, &mut syms);
    syms.truncate(m);
    let mut img = syms.clone();
    if func {
        for v in img.iter_mut() {
            *v = syms[below(rng, m)];
        }
    } else {
        shuffle(rng, &mut img);
    }
    let mut f = [0usize; HOP_S];
    for (a, b) in syms.iter().zip(&img) {
        f[*a] = *b;
    }
    let mut order: Vec<usize> = (0..m).collect();
    shuffle(rng, &mut order);
    let t = HOP_LEN;
    let mut s = Sample {
        x: vec![pad; t],
        y: vec![0.0; t],
        m: vec![0.0; t],
        bucket: vec![0; t],
        path: vec![Vec::new(); t],
    };
    let start = t - kq - 1 - m;
    for (i, &o) in order.iter().enumerate() {
        s.x[start + i] = (HOP_S + 2 + syms[o] * HOP_S + img[o]) as f32;
    }
    let mut cur = syms[below(rng, m)];
    s.x[t - kq - 1] = cur as f32;
    let mut walk: Vec<f32> = Vec::new();
    for j in 1..=kq {
        let p = t - kq - 1 + j;
        cur = f[cur];
        walk.push(cur as f32);
        s.path[p] = walk.clone();
        s.x[p] = hop;
        s.y[p] = cur as f32;
        s.m[p] = (j <= ksup) as u8 as f32;
        s.bucket[p] = j as u8;
    }
    s
}

const CH_V: usize = 16;
const CH_C: usize = 8;
const CH_Q: usize = 4;
const CH_LEN: usize = 2 * CH_V + CH_Q;

fn sample_chain(rng: &mut Rng, maxhops: usize, p_const: f64, p_chain: f64) -> Sample {
    let mut gen: Vec<usize> = (0..CH_V).collect();
    shuffle(rng, &mut gen);
    let (mut rhs, mut hops, mut root) = ([0usize; CH_V], [0usize; CH_V], [0usize; CH_V]);
    for i in 0..CH_V {
        let v = gen[i];
        let (r_const, r_chain, c) = (unif(rng), unif(rng), below(rng, CH_C));
        let eligible: Vec<usize> = gen[..i].iter().copied().filter(|&u| hops[u] < maxhops).collect();
        let pick = below(rng, eligible.len().max(1));
        if i == 0 || r_const < p_const || eligible.is_empty() {
            (rhs[v], hops[v], root[v]) = (CH_V + c, 1, c);
        } else {
            let prev = gen[i - 1];
            let u = if r_chain < p_chain && hops[prev] < maxhops { prev } else { eligible[pick] };
            (rhs[v], hops[v], root[v]) = (u, hops[u] + 1, root[u]);
        }
    }
    let mut order: Vec<usize> = (0..CH_V).collect();
    shuffle(rng, &mut order);
    let t = CH_LEN;
    let mut s = Sample {
        x: vec![0.0; t],
        y: vec![0.0; t],
        m: vec![0.0; t],
        bucket: vec![0; t],
        path: vec![Vec::new(); t],
    };
    for (i, &v) in order.iter().enumerate() {
        s.x[2 * i] = v as f32;
        s.x[2 * i + 1] = rhs[v] as f32;
    }
    shuffle(rng, &mut order);
    for (i, &v) in order[..CH_Q].iter().enumerate() {
        let p = 2 * CH_V + i;
        s.x[p] = v as f32;
        s.y[p] = (CH_V + root[v]) as f32;
        s.m[p] = 1.0;
        s.bucket[p] = hops[v] as u8;
    }
    s
}

const RES_S: usize = 16;
const RES_Q: usize = 4;
const RES_LEN: usize = RES_S + RES_Q;
const RES_VOCAB: usize = RES_S + 1 + RES_S * RES_S;

/// `res` (resolve to the root; a fixed-point task): 16 symbols (tokens 0..15),
/// `PAD` = 16, one token per pair `(a, g(a))` = `17 + 16a + g(a)`, window of 20:
/// `PAD… | m pair tokens in random order | 4 distinct query symbols`.
/// `g` is a forest on `m` symbols: built in a random order, the first is a
/// root (`g(a) = a`, listed as the pair `(a, a)`); each later one is a root
/// with probability `p_root`, else it points to an earlier symbol of depth
/// `< maxdepth` (the previous one with probability `p_chain`, else a uniform
/// eligible one). Target at a query `x`: its root `g^inf(x)`;
/// bucket = depth + 1 (1 = a root, 2 = one look-up, ...).
fn sample_res(rng: &mut Rng, m_lo: usize, m_hi: usize, maxdepth: usize, p_root: f64, p_chain: f64) -> Sample {
    let m = m_lo + below(rng, m_hi - m_lo + 1);
    let mut gen: Vec<usize> = (0..RES_S).collect();
    shuffle(rng, &mut gen);
    gen.truncate(m);
    let (mut to, mut depth, mut root) = ([0usize; RES_S], [0usize; RES_S], [0usize; RES_S]);
    for i in 0..m {
        let v = gen[i];
        let (r_root, r_chain) = (unif(rng), unif(rng));
        let eligible: Vec<usize> = gen[..i].iter().copied().filter(|&u| depth[u] < maxdepth).collect();
        let pick = below(rng, eligible.len().max(1));
        if i == 0 || r_root < p_root || eligible.is_empty() {
            (to[v], depth[v], root[v]) = (v, 0, v);
        } else {
            let prev = gen[i - 1];
            let u = if r_chain < p_chain && depth[prev] < maxdepth { prev } else { eligible[pick] };
            (to[v], depth[v], root[v]) = (u, depth[u] + 1, root[u]);
        }
    }
    let t = RES_LEN;
    let mut s = Sample {
        x: vec![RES_S as f32; t],
        y: vec![0.0; t],
        m: vec![0.0; t],
        bucket: vec![0; t],
        path: vec![Vec::new(); t],
    };
    let mut order = gen.clone();
    shuffle(rng, &mut order);
    let start = t - RES_Q - m;
    for (i, &v) in order.iter().enumerate() {
        s.x[start + i] = (RES_S + 1 + v * RES_S + to[v]) as f32;
    }
    shuffle(rng, &mut order);
    for (i, &v) in order[..RES_Q].iter().enumerate() {
        let p = t - RES_Q + i;
        s.x[p] = v as f32;
        s.y[p] = root[v] as f32;
        let mut u = v;
        loop {
            u = to[u];
            s.path[p].push(u as f32);
            if to[u] == u {
                break;
            }
        }
        s.m[p] = 1.0;
        s.bucket[p] = depth[v] as u8 + 1;
    }
    s
}

/// `res2`: like `res`, but `s` symbols (default 40), factored pair tokens (`LM_PAIR=1`: pair `(a, g(a))`
/// = `a + V*g(a)`, query `x` = `x + V*s`, pad = `s + V*s`, `V = s + 1`) and a forest of `r` copies of ONE
/// random tree shape of `s / r` nodes (depth `<= maxdepth`; node i hangs under i - 1 with probability
/// `p_chain`, else under a uniform earlier node). Tree size and shape say nothing about the root, so a
/// model that cannot chain scores 1/r on queries of depth >= 2. Bucket = depth + 1.
fn sample_res2(rng: &mut Rng, s: usize, r: usize, maxdepth: usize, p_chain: f64) -> Sample {
    sample_res2_m(rng, s, s, r, maxdepth, p_chain)
}

/// `sample_res2` with `m_pairs <= s` stored pairs (`r` identical trees of `m_pairs / r` nodes;
/// remaining `s - r * (m_pairs / r)` slots are padded). Identical to `sample_res2` when `m_pairs == s`.
fn sample_res2_m(rng: &mut Rng, s: usize, m_pairs: usize, r: usize, maxdepth: usize, p_chain: f64) -> Sample {
    let n = (m_pairs.min(s) / r).max(1);
    let v = s + 1;
    let (mut par, mut dep) = (vec![0usize; n], vec![0usize; n]);
    for i in 1..n {
        let eligible: Vec<usize> = (0..i).filter(|&u| dep[u] < maxdepth).collect();
        let u = if unif(rng) < p_chain && dep[i - 1] < maxdepth { i - 1 } else { eligible[below(rng, eligible.len())] };
        (par[i], dep[i]) = (u, dep[u] + 1);
    }
    let mut lab: Vec<usize> = (0..s).collect();
    shuffle(rng, &mut lab);
    let node = |k: usize, i: usize| lab[k * n + i];
    let t = s + RES_Q;
    let pad = (s + v * s) as f32;
    let mut out = Sample { x: vec![pad; t], y: vec![0.0; t], m: vec![0.0; t], bucket: vec![0; t], path: vec![Vec::new(); t] };
    // flat ids k * n + i
    let mut all: Vec<usize> = (0..r * n).collect();
    shuffle(rng, &mut all);
    let start = t - RES_Q - r * n;
    for (j, &(k, i)) in all.iter().map(|&q| (q / n, q % n)).collect::<Vec<_>>().iter().enumerate() {
        out.x[start + j] = (node(k, i) + v * node(k, par[i])) as f32;
    }
    shuffle(rng, &mut all);
    let nq = RES_Q.min(all.len());
    for (j, &(k, i)) in all[..nq].iter().map(|&q| (q / n, q % n)).collect::<Vec<_>>().iter().enumerate() {
        let p = t - RES_Q + j;
        out.x[p] = (node(k, i) + v * s) as f32;
        out.y[p] = node(k, 0) as f32;
        let mut u = i;
        loop {
            u = par[u];
            out.path[p].push(node(k, u) as f32);
            if u == 0 {
                break;
            }
        }
        out.m[p] = 1.0;
        out.bucket[p] = dep[i] as u8 + 1;
    }
    out
}

/// Everything a task needs: vocabulary, training generator, named test sets.
struct Spec {
    vocab: usize,
    len: usize,
    buckets: usize,
    train: Box<dyn Fn(&mut Rng) -> Sample>,
    sets: Vec<(String, usize, Vec<Sample>)>,
}

fn spec(task: &str, n_test: usize) -> Spec {
    let make = |i: usize, f: &dyn Fn(&mut Rng) -> Sample| -> Vec<Sample> {
        let mut rng = Rng::new(5000 + i as u64);
        (0..n_test).map(|_| f(&mut rng)).collect()
    };
    match task {
        "hop" => {
            let func = env_or("HOP_FUNC", 0) == 1;
            let (lo, hi): (usize, usize) = (env_or("HOP_M_LO", 4), env_or("HOP_M_HI", 8));
            let ksup: usize = env_or("HOP_KSUP", 4);
            let mut sets = Vec::new();
            for (i, m) in [8usize, 10, 12].into_iter().enumerate() {
                sets.push((format!("m{m}"), HOP_LEN, make(i, &|r| sample_hop(r, m, m, HOP_KQ, HOP_KQ, func))));
            }
            for (i, kq) in [1usize, 2, 4, 8].into_iter().enumerate() {
                sets.push((format!("kq{kq}"), HOP_LEN, make(10 + i, &|r| sample_hop(r, 8, 8, kq, kq, func))));
            }
            Spec {
                vocab: HOP_VOCAB,
                len: HOP_LEN,
                buckets: HOP_KQ + 1,
                train: Box::new(move |r| sample_hop(r, lo, hi, HOP_KQ, ksup, func)),
                sets,
            }
        }
        "res" => {
            let dtrain: usize = env_or("RES_TRAIN", 4);
            let (lo, hi): (usize, usize) = (env_or("RES_M_LO", 8), env_or("RES_M_HI", RES_S));
            let mut sets = vec![("in".to_string(), RES_LEN, make(0, &|r| sample_res(r, lo, hi, dtrain, 0.25, 0.6)))];
            // tests: all 16 symbols, long chains, about three roots (so the root cannot be guessed)
            for (i, h) in [2usize, 4, 8, 12].into_iter().enumerate() {
                sets.push((format!("d{h}"), RES_LEN, make(1 + i, &|r| sample_res(r, RES_S, RES_S, h, 0.2, 0.9))));
            }
            if env_or("RES_D15", 0) == 1 {
                // held out past a curriculum to 12: the deepest chains 16 symbols allow (depth 13..15)
                sets.push(("d15".to_string(), RES_LEN, make(9, &|r| sample_res(r, RES_S, RES_S, 15, 0.1, 0.97))));
            }
            Spec {
                vocab: RES_VOCAB,
                len: RES_LEN,
                buckets: RES_S + 1,
                train: Box::new(move |r| sample_res(r, lo, hi, dtrain, 0.25, 0.6)),
                sets,
            }
        }
        "res2" => {
            let rs: usize = env_or("RES2_S", 40);
            let dtrain: usize = env_or("RES_TRAIN", 4);
            let m_lo: usize = env_or("RES2_M_LO", 0);
            let tr = move |r: &mut Rng| {
                let k = 2 + below(r, 2);
                if m_lo > 0 {
                    // variable number of stored pairs in m_lo..=rs (rounded to multiple of k)
                    let m = m_lo + below(r, rs.saturating_sub(m_lo) + 1);
                    let m = (m / k).max(2) * k;
                    sample_res2_m(r, rs, m, k, dtrain, 0.85)
                } else {
                    sample_res2(r, rs, k, dtrain, 0.85)
                }
            };
            if env_or("RES2_DUMP", 0) == 1 {
                let smp = tr(&mut Rng::new(1));
                let v = rs + 1;
                let dec: Vec<String> = smp.x.iter().map(|&c| { let c = c as usize; format!("{}>{}", c % v, c / v) }).collect();
                eprintln!("x {}\ny {:?}\nm {:?}\nbucket {:?}\npath {:?}", dec.join(" "), smp.y, smp.m, smp.bucket, smp.path);
            }
            let mut sets = vec![("in".to_string(), rs + RES_Q, make(0, &tr))];
            for (i, h) in [2usize, 4, 8, 12].into_iter().enumerate() {
                sets.push((format!("d{h}"), rs + RES_Q, make(1 + i, &|r| sample_res2(r, rs, 3, h, 0.95))));
            }
            // held out: two trees of rs/2, depth up to 16
            sets.push(("d16".to_string(), rs + RES_Q, make(9, &|r| sample_res2(r, rs, 2, 16, 0.95))));
            if env_or("RES2_CAP", 0) == 1 {
                // capacity curve: accuracy vs number of stored pairs m (2 identical trees of m/2 nodes, depth <= dtrain)
                let cap_d = dtrain.max(2);
                for (i, m) in [4usize, 8, 12, 16, 20, 24, 32, 40, 48].into_iter().enumerate() {
                    if m <= rs {
                        sets.push((format!("c{m}"), rs + RES_Q, make(20 + i, &|r| sample_res2_m(r, rs, m, 2, cap_d, 0.95))));
                    }
                }
            }
            Spec {
                // without LM_PAIR every combined id is its own token
                vocab: if env_or("LM_PAIR", 0) == 1 { rs + 1 } else { (rs + 1) * (rs + 1) },
                len: rs + RES_Q,
                buckets: rs / 2 + 1,
                train: Box::new(tr),
                sets,
            }
        }
        "chain" => {
            let dtrain: usize = env_or("CHAIN_TRAIN", 4);
            let mut sets = vec![("in".to_string(), CH_LEN, make(0, &|r| sample_chain(r, dtrain, 0.3, 0.5)))];
            for (i, h) in [1usize, 2, 4, 8, 16].into_iter().enumerate() {
                let (pc, pch) = if h == 16 { (0.05, 0.9) } else { (0.1, 0.85) };
                sets.push((format!("h{h}"), CH_LEN, make(1 + i, &|r| sample_chain(r, h, pc, pch))));
            }
            Spec {
                vocab: CH_V + CH_C,
                len: CH_LEN,
                buckets: CH_V + 1,
                train: Box::new(move |r| sample_chain(r, dtrain, 0.3, 0.5)),
                sets,
            }
        }
        _ => {
            let anc = task == "anc2";
            // test sets: (name, len, maxdepth, p_open)
            let sets: [(&str, usize, usize, f64); 4] = [
                ("in", TRAIN_LEN, TRAIN_DEPTH, 0.5),
                ("deep", TRAIN_LEN, 20, 0.7),
                ("long", 4 * TRAIN_LEN, TRAIN_DEPTH, 0.5),
                ("longdeep", 4 * TRAIN_LEN, 20, 0.6),
            ];
            Spec {
                vocab: 2 * K,
                len: TRAIN_LEN,
                buckets: 3,
                train: Box::new(move |r| sample(r, TRAIN_LEN, TRAIN_DEPTH, 0.5, anc)),
                sets: sets
                    .iter()
                    .enumerate()
                    .map(|(i, &(name, len, md, p))| (name.to_string(), len, make(i, &|r| sample(r, len, md, p, anc))))
                    .collect(),
            }
        }
    }
}

struct Evaler {
    lm: LmGraph,
    prog: Program,
    couts: Vec<TensorId>,
    batch: usize,
    seq: usize,
    vocab: usize,
    /// graph repeats (0: the model has no repeat count)
    kmax: usize,
}

#[derive(Default, Clone)]
struct Score {
    hit: Vec<f64>,
    n: Vec<f64>,
    nll: f64,
    /// per block: mean settle steps applied
    used: Vec<f64>,
    /// per block: worst | ‖ψ‖ − 1 |
    norm_dev: Vec<f64>,
    /// per block, by settle step 0..=kmax: mean energy, mean lse energy, mean and worst max-torque
    energy: Vec<Vec<f64>>,
    lse: Vec<Vec<f64>>,
    torque: Vec<Vec<f64>>,
    torque_worst: Vec<Vec<f64>>,
    /// per block: (window, step) pairs where the energy rose by more than 1e-5, the largest rise, same for lse
    rises: Vec<[f64; 4]>,
    windows: f64,
    /// last block: settle steps used, summed by the window's hardest bucket, and window counts
    used_by: Vec<f64>,
    used_n: Vec<f64>,
}

impl Evaler {
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], batch: usize, seq: usize, kmax: usize) -> Self {
        let lm = if kmax > 0 {
            lm_forward(&cfg.dims_eval(batch, seq, kmax))
        } else {
            lm_forward(&cfg.dims(batch, seq, cfg.passes, false))
        };
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let mut outs = vec![lm.logits, lm.nll];
        for d in &lm.diag {
            if let (Some(u), Some(nd)) = (d.used, d.norm_dev) {
                outs.extend([u, nd]);
                outs.extend(&d.torque);
                outs.extend(&d.energy);
                outs.extend(&d.lse);
            }
        }
        let (prog, couts) = compile(rt, &lm.graph, &outs, &[], &inputs);
        Self { lm, prog, couts, batch, seq, vocab: cfg.vocab, kmax }
    }

    fn load(&self, rt: &Runtime, params: &[Vec<f64>]) {
        for (&p, v) in self.lm.params.iter().zip(params) {
            let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            self.prog.write(rt, self.prog.input(input_index(&self.lm.graph, p)), &v);
        }
    }

    /// Score `samples` with `k` repeats (ignored without a repeat count) and
    /// halting threshold `eps` (settling core; negative = never halt).
    fn score(&self, rt: &Runtime, samples: &[Sample], k: usize, eps: f32, buckets: usize, want_diag: bool) -> Score {
        let (b, t, vocab) = (self.batch, self.seq, self.vocab);
        let inp = |x: TensorId| self.prog.input(input_index(&self.lm.graph, x));
        let (tok, tgt) = (inp(self.lm.tokens), inp(self.lm.targets));
        if let Some(c) = self.lm.pass_count {
            self.prog.write(rt, inp(c), &vec![k as f32; b]);
        }
        if let Some(e) = self.lm.halt_eps {
            self.prog.write(rt, inp(e), &[eps]);
        }
        let has_diag = self.lm.diag.iter().any(|d| d.used.is_some());
        let nl = if has_diag { self.lm.diag.len() } else { 0 };
        let np = self.kmax + 1;
        let mut sc = Score {
            hit: vec![0.0; buckets],
            n: vec![0.0; buckets],
            used: vec![0.0; nl],
            norm_dev: vec![0.0; nl],
            energy: vec![vec![0.0; np]; nl],
            lse: vec![vec![0.0; np]; nl],
            torque: vec![vec![0.0; np]; nl],
            torque_worst: vec![vec![0.0; np]; nl],
            rises: vec![[0.0; 4]; nl],
            used_by: vec![0.0; buckets],
            used_n: vec![0.0; buckets],
            ..Default::default()
        };
        let mut nll_n = 0.0f64;
        for chunk in samples.chunks(b) {
            let mut x = vec![0.0f32; b * t];
            let mut y = vec![0.0f32; b * t];
            for (i, s) in chunk.iter().enumerate() {
                x[i * t..(i + 1) * t].copy_from_slice(&s.x);
                y[i * t..(i + 1) * t].copy_from_slice(&s.y);
            }
            self.prog.write(rt, tok, &x);
            self.prog.write(rt, tgt, &y);
            if let Some(q) = self.lm.qmask {
                let mut qv = vec![0.0f32; b * t];
                for (i, s) in chunk.iter().enumerate() {
                    for j in 0..t {
                        qv[i * t + j] = (s.bucket[j] > 0) as u8 as f32;
                    }
                }
                self.prog.write(rt, inp(q), &qv);
            }
            self.prog.run(rt);
            let logits = self.prog.read(rt, self.couts[0]);
            let nll = self.prog.read(rt, self.couts[1]);
            for (i, s) in chunk.iter().enumerate() {
                for j in 0..t {
                    let bk = s.bucket[j] as usize;
                    if bk == 0 {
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
                    sc.hit[bk] += (fin && best == s.y[j] as usize) as u8 as f64;
                    sc.n[bk] += 1.0;
                    sc.nll += if fin { nll[i * t + j] as f64 } else { 0.0 };
                    nll_n += 1.0;
                }
            }
            let nw = chunk.len();
            sc.windows += nw as f64;
            let mut at = 2;
            for l in 0..nl {
                let used = self.prog.read(rt, self.couts[at]);
                let nd = self.prog.read(rt, self.couts[at + 1]);
                at += 2;
                // per query token (used is [b, t]): mean over a window's queries, and by each query's own bucket
                for (w, s) in chunk.iter().enumerate() {
                    let qs: Vec<usize> = (0..t).filter(|&j| s.bucket[j] > 0).collect();
                    let mean = qs.iter().map(|&j| used[w * t + j] as f64).sum::<f64>() / qs.len().max(1) as f64;
                    sc.used[l] += mean;
                    if l + 1 == nl {
                        for &j in &qs {
                            sc.used_by[s.bucket[j] as usize] += used[w * t + j] as f64;
                            sc.used_n[s.bucket[j] as usize] += 1.0;
                        }
                    }
                }
                sc.norm_dev[l] = nd[..nw].iter().fold(sc.norm_dev[l], |a, &v| a.max(v as f64));
                let has_lse = !self.lm.diag[l].lse.is_empty();
                if !want_diag {
                    at += np * (2 + has_lse as usize);
                    continue;
                }
                let mut series = |at: &mut usize| -> Vec<Vec<f32>> {
                    let v = (0..np).map(|p| self.prog.read(rt, self.couts[*at + p])).collect();
                    *at += np;
                    v
                };
                let tq = series(&mut at);
                let en = series(&mut at);
                let ls = if has_lse { series(&mut at) } else { Vec::new() };
                for p in 0..np {
                    for w in 0..nw {
                        sc.torque[l][p] += tq[p][w] as f64;
                        sc.torque_worst[l][p] = sc.torque_worst[l][p].max(tq[p][w] as f64);
                        sc.energy[l][p] += en[p][w] as f64;
                        if has_lse {
                            sc.lse[l][p] += ls[p][w] as f64;
                        }
                        if p > 0 {
                            let rise = (en[p][w] - en[p - 1][w]) as f64;
                            if rise > 1e-5 {
                                sc.rises[l][0] += 1.0;
                            }
                            sc.rises[l][1] = sc.rises[l][1].max(rise);
                            if has_lse {
                                let rise = (ls[p][w] - ls[p - 1][w]) as f64;
                                if rise > 1e-5 {
                                    sc.rises[l][2] += 1.0;
                                }
                                sc.rises[l][3] = sc.rises[l][3].max(rise);
                            }
                        }
                    }
                }
            }
        }
        sc.nll /= nll_n.max(1.0);
        let w = sc.windows.max(1.0);
        for l in 0..nl {
            sc.used[l] /= w;
            for p in 0..np {
                sc.torque[l][p] /= w;
                sc.energy[l][p] /= w;
                sc.lse[l][p] /= w;
            }
        }
        sc
    }
}

fn jlist(v: &[f64], prec: usize) -> String {
    let s: Vec<String> = v.iter().map(|x| format!("{x:.prec$}")).collect();
    format!("[{}]", s.join(", "))
}

fn acc_of(sc: &Score) -> Vec<f64> {
    sc.hit.iter().zip(&sc.n).map(|(h, n)| if *n > 0.0 { h / n } else { -1.0 }).collect()
}

/// The f64 interpreter of the uncompiled eval graph against the CUDA program:
/// nll and (settling core) torque / energy of `nb` windows at `k` repeats.
fn interp_check(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], w: &[Sample], seq: usize, k: usize, graph_k: usize) {
    let nb = w.len();
    let ev = Evaler::new(rt, cfg, params, nb, seq, graph_k);
    let lmf = &ev.lm;
    let mut set = weights_of(lmf, params);
    let flat = |f: fn(&Sample) -> &Vec<f32>| -> Vec<f64> {
        w.iter().flat_map(|s| f(s).iter().map(|&v| v as f64)).collect()
    };
    set.push((lmf.tokens, flat(|s| &s.x)));
    set.push((lmf.targets, flat(|s| &s.y)));
    if let Some(c) = lmf.pass_count {
        set.push((c, vec![k as f64; nb]));
    }
    if let Some(e) = lmf.halt_eps {
        set.push((e, vec![-1.0]));
    }
    let qv: Vec<f64> = w.iter().flat_map(|s| s.bucket.iter().map(|&v| (v > 0) as u8 as f64)).collect();
    if let Some(q) = lmf.qmask {
        set.push((q, qv.clone()));
    }
    let ins = inputs_of(&lmf.graph, &set);
    let mut outs = vec![lmf.nll];
    for d in &lmf.diag {
        outs.extend(&d.torque);
        outs.extend(&d.energy);
        outs.extend(d.norm_dev);
    }
    let got = lmf.graph.eval(&ins, &outs);
    // CUDA
    let inp = |x: TensorId| ev.prog.input(input_index(&lmf.graph, x));
    let f32s = |v: Vec<f64>| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    ev.prog.write(rt, inp(lmf.tokens), &f32s(flat(|s| &s.x)));
    ev.prog.write(rt, inp(lmf.targets), &f32s(flat(|s| &s.y)));
    if let Some(c) = lmf.pass_count {
        ev.prog.write(rt, inp(c), &vec![k as f32; nb]);
    }
    if let Some(e) = lmf.halt_eps {
        ev.prog.write(rt, inp(e), &[-1.0]);
    }
    if let Some(q) = lmf.qmask {
        ev.prog.write(rt, inp(q), &f32s(qv.clone()));
    }
    ev.prog.run(rt);
    let cu = to_f64(&ev.prog.read(rt, ev.couts[1]));
    let mut worst = 0.0f64;
    let (mut a, mut c) = (0.0, 0.0);
    for (i, s) in w.iter().enumerate() {
        for j in 0..seq {
            if s.bucket[j] > 0 {
                worst = worst.max((got[0][i * seq + j] - cu[i * seq + j]).abs());
                a += got[0][i * seq + j];
                c += 1.0;
            }
        }
    }
    let mut line = format!(
        "check ({nb} windows, {k} of {graph_k} repeats): interpreter nll {:.6}, worst |CUDA - interpreter| nll {:.2e}",
        a / c,
        worst
    );
    // diag series: couts = [logits, nll, (used, norm_dev, torque.., energy.., lse..) per block]
    let (mut at_c, mut at_i) = (2, 1);
    let np = graph_k + 1;
    for d in &lmf.diag {
        if d.used.is_none() {
            continue;
        }
        at_c += 2;
        let (mut wt, mut we, mut nd) = (0.0f64, 0.0f64, 0.0f64);
        nd = nd.max(0.0);
        for p in 0..np {
            let cu_t = to_f64(&ev.prog.read(rt, ev.couts[at_c + p]));
            let cu_e = to_f64(&ev.prog.read(rt, ev.couts[at_c + np + p]));
            wt = wt.max(max_abs_diff(&cu_t, &got[at_i + p]));
            we = we.max(max_abs_diff(&cu_e, &got[at_i + np + p]));
        }
        for v in &got[at_i + 2 * np] {
            nd = f64::max(nd, *v);
        }
        at_c += np * (2 + !d.lse.is_empty() as usize);
        at_i += 2 * np + 1;
        line += &format!("; block: torque diff {wt:.2e}, energy diff {we:.2e}, f64 norm dev {nd:.2e}");
    }
    println!("{line}");
}

/// Finite differences of the training graph's loss against its backward, in
/// the f64 interpreter, on a tiny random batch (`LM_BATCH` 2, `LM_CTX` 10).
pub fn fd_check(mut cfg: Cfg) {
    cfg.vocab = 12;
    let (b, t): (usize, usize) = (env_or("LM_BATCH", 2), env_or("LM_CTX", 10));
    let (passes, per_window) = cfg.train_passes();
    let step = lm_train(&cfg.dims(b, t, passes, per_window), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let mut rng = Rng::new(11);
    let mut params = cfg.init();
    for v in params.iter_mut().flatten() {
        *v += 0.05 * rng.normal();
    }
    let toks: Vec<f64> = (0..b * t).map(|_| below(&mut rng, cfg.vocab) as f64).collect();
    let tgts: Vec<f64> = (0..b * t).map(|_| below(&mut rng, cfg.vocab) as f64).collect();
    let counts: Vec<f64> = (0..b).map(|i| (1 + (i + passes - 1) % passes) as f64).collect();
    let dir: Vec<Vec<f64>> = params.iter().map(|p| p.iter().map(|_| rng.normal()).collect()).collect();
    let run = |p: &[Vec<f64>], outs: &[TensorId]| {
        let mut set = weights_of(lm, p);
        set.push((lm.tokens, toks.clone()));
        set.push((lm.targets, tgts.clone()));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        if let Some(c) = lm.pass_count {
            set.push((c, counts.clone()));
        }
        for &w in &lm.still_w {
            set.push((w, vec![1.0; b]));
        }
        if let Some(q) = lm.qmask {
            set.push((q, (0..b * t).map(|i| (i % 3 == 0) as u8 as f64).collect()));
        }
        let nr = lm.round_w.len();
        for (r, &w) in lm.round_w.iter().enumerate() {
            // window i stops after 1 + i % nr rounds
            set.push((w, (0..b).map(|i| if r <= i % nr { 1.0 / (1 + i % nr) as f64 } else { 0.0 }).collect()));
        }
        lm.graph.eval(&inputs_of(&lm.graph, &set), outs)
    };
    let mut outs = vec![lm.loss];
    outs.extend(&step.grads);
    let got = run(&params, &outs);
    let analytic: f64 = got[1..]
        .iter()
        .zip(&dir)
        .map(|(g, d)| g.iter().zip(d).map(|(a, b)| a * b).sum::<f64>())
        .sum();
    println!("fdcheck: model {} passes {passes} per_window {per_window} counts {counts:?} loss {:.9}", cfg.model, got[0][0]);
    for h in [1e-4, 1e-5, 1e-6] {
        let shift = |sign: f64| -> Vec<Vec<f64>> {
            params
                .iter()
                .zip(&dir)
                .map(|(p, d)| p.iter().zip(d).map(|(a, b)| a + sign * h * b).collect())
                .collect()
        };
        let (lp, lmn) = (run(&shift(1.0), &[lm.loss])[0][0], run(&shift(-1.0), &[lm.loss])[0][0]);
        let fd = (lp - lmn) / (2.0 * h);
        println!(
            "  h {h:.0e}: finite difference {fd:.9}  backward {analytic:.9}  rel err {:.2e}",
            (fd - analytic).abs() / analytic.abs().max(1e-12)
        );
    }
    // per-weight gradient norms (a zero norm = a weight the graph does not use)
    let names: Vec<f64> = got[1..].iter().map(|g| g.iter().map(|v| v * v).sum::<f64>().sqrt()).collect();
    println!("  grad norms: {}", jlist(&names, 5));
}

pub fn run_task(mut cfg: Cfg) {
    let task = std::env::var("TASK").unwrap_or_else(|_| "close".into());
    let n_test: usize = env_or("LM_EVAL", 512);
    let sp = spec(&task, n_test);
    cfg.vocab = sp.vocab;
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
    let ctx = sp.len;

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("task {task} params {n_params}");
    let rt = cuda();
    let (passes, per_window) = cfg.train_passes();
    let step = lm_train(&cfg.dims(batch, ctx, passes, per_window), beta1, beta2, 1e-8);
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
    let count_in = lm.pass_count.map(|t| input(&prog, t));
    let round_in: Vec<TensorId> = lm.round_targets.iter().map(|&t| input(&prog, t)).collect();
    let mut yr: Vec<Vec<f32>> = vec![vec![0.0f32; batch * ctx]; round_in.len()];
    let still_in: Vec<TensorId> = lm.still_w.iter().map(|&t| input(&prog, t)).collect();
    let mut sw: Vec<Vec<f32>> = vec![vec![0.0f32; batch]; still_in.len()];
    let rp_min: usize = env_or("LM_RP_MIN", 1usize).min(passes.max(1));
    // target schedule, for every model alike: LM_TGT_EXP=1 -> round r is supervised on 2^(r+1) - 1 look-ups
    let dbl = env_or("LM_TGT_EXP", 0) == 1;
    let qm_in = lm.qmask.map(|t| input(&prog, t));
    let rw_in: Vec<TensorId> = lm.round_w.iter().map(|&t| input(&prog, t)).collect();
    let mut rwv: Vec<Vec<f32>> = vec![vec![0.0f32; batch]; rw_in.len()];
    // depth curriculum on res: the depth cap rises from 4 to RES_CURR over the first half
    let curr: usize = if task == "res" || task == "res2" { env_or("RES_CURR", 0) } else { 0 };
    let rs2: usize = env_or("RES2_S", 40);
    let (res_lo, res_hi): (usize, usize) = (env_or("RES_M_LO", 8), env_or("RES_M_HI", RES_S));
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

    // repeat counts scored at test time
    let ks: Vec<usize> = if cfg.repeats() {
        std::env::var("LM_PASS_EVAL")
            .unwrap_or_else(|_| "1,2,4,8,16,32,64".into())
            .split(',')
            .filter_map(|v| v.parse().ok())
            .collect()
    } else {
        Vec::new()
    };
    let kmax = ks.iter().copied().max().unwrap_or(0);
    let settle = cfg.spin() && cfg.opts().settle;
    let eps_list: Vec<f32> = if settle {
        std::env::var("LM_HALT_EPS")
            .unwrap_or_else(|_| "0.3,0.1,0.03,0.01".into())
            .split(',')
            .filter_map(|v| v.parse().ok())
            .collect()
    } else {
        Vec::new()
    };
    let mut lens: Vec<usize> = sp.sets.iter().map(|s| s.1).collect();
    lens.sort();
    lens.dedup();
    let eb: usize = env_or("LM_EVAL_BATCH", 32);
    let evs: Vec<(usize, Evaler)> = lens
        .iter()
        .map(|&len| (len, Evaler::new(&rt, &cfg, &init, if len > 100 { eb / 4 } else { eb }, len, kmax)))
        .collect();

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
        let mut krng = Rng::new(700 + seed);
        let t0 = Instant::now();
        let (mut x, mut y, mut m) = (
            vec![0.0f32; batch * ctx],
            vec![0.0f32; batch * ctx],
            vec![0.0f32; batch * ctx],
        );
        let mut stop = vec![0.0f32; batch];
        let mut running = 0.0f64;
        let mut last = f64::NAN;
        let log = steps / 5;
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let lr_t = lr * (0.05 + 0.95 * cos);
            let mut count = 0.0f32;
            let dcap = if curr > 0 {
                let f = (s as f64 / (0.5 * steps as f64)).min(1.0);
                let lo: usize = env_or("RES_CURR_LO", 4);
                lo + ((curr.saturating_sub(lo)) as f64 * f).round() as usize
            } else {
                0
            };
            for b in 0..batch {
                let smp = if curr > 0 && task == "res2" {
                    let k = 2 + below(&mut rng, 2);
                    sample_res2(&mut rng, rs2, k, dcap, 0.85)
                } else if curr > 0 {
                    // half the windows as `in`, half long chains as the d* test sets
                    if b % 2 == 0 {
                        sample_res(&mut rng, res_lo, res_hi, dcap, 0.25, 0.6)
                    } else {
                        sample_res(&mut rng, RES_S, RES_S, dcap, 0.2, 0.9)
                    }
                } else {
                    (sp.train)(&mut rng)
                };
                x[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.x);
                y[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.y);
                m[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.m);
                count += smp.m.iter().sum::<f32>();
                // stillness weight: on the state after r + 1 steps once r + 1 >= the window's look-ups
                let need = smp.path.iter().map(|p| p.len()).max().unwrap_or(0);
                // pointer doubling: rounds needed for `need` look-ups = ceil(log2(need + 1))
                let need = if dbl { (usize::BITS - need.leading_zeros()) as usize } else { need };
                for (r, row) in sw.iter_mut().enumerate() {
                    row[b] = (r + 1 >= need) as u8 as f32;
                }
                if !rwv.is_empty() {
                    // a random number of supervised rounds, at least the window's look-ups
                    let nr = rwv.len();
                    let lo = need.clamp(1, nr);
                    let rb = lo + below(&mut krng, nr + 1 - lo);
                    for (r, row) in rwv.iter_mut().enumerate() {
                        row[b] = if r < rb { 1.0 / rb as f32 } else { 0.0 };
                    }
                }
                for (r, row) in yr.iter_mut().enumerate() {
                    for p in 0..ctx {
                        let path = &smp.path[p];
                        // after r + 1 rounds: r + 1 look-ups, or 2^(r+1) - 1 with doubling
                        let hops = if dbl { (1usize << (r + 1).min(20)) - 1 } else { r + 1 };
                        row[b * ctx + p] = if path.is_empty() { smp.y[p] } else { path[(hops - 1).min(path.len() - 1)] };
                    }
                }
                stop[b] = (rp_min + below(&mut krng, passes.max(1) + 1 - rp_min)) as f32;
            }
            // loss = mean over the masked positions (the graph divides by ctx)
            let w = ctx as f32 / count.max(1.0);
            m.iter_mut().for_each(|v| *v *= w);
            prog.write(&rt, tok, &x);
            prog.write(&rt, tgt, &y);
            prog.write(&rt, msk, &m);
            for (i, row) in round_in.iter().zip(&yr) {
                prog.write(&rt, *i, row);
            }
            for (i, row) in still_in.iter().zip(&sw) {
                prog.write(&rt, *i, row);
            }
            for (i, row) in rw_in.iter().zip(&rwv) {
                prog.write(&rt, *i, row);
            }
            if let Some(q) = qm_in {
                // m is already scaled by the loss weight: 1 on every scored token
                let qv: Vec<f32> = m.iter().map(|&v| (v > 0.0) as u8 as f32).collect();
                prog.write(&rt, q, &qv);
            }
            if let Some(c) = count_in {
                prog.write(&rt, c, &stop);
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
        for (_, ev) in &evs {
            ev.load(&rt, &params);
        }
        if seed == seeds[0] && env_or("LM_CHECK", 1) == 1 {
            let nb = 4;
            let set = &sp.sets[sp.sets.len().min(2) - 1];
            let gk = kmax.min(3);
            interp_check(&rt, &cfg, &params, &set.2[..nb], set.1, gk.max(1).min(2), gk);
        }
        let mut cols = Vec::new();
        for (name, len, samples) in &sp.sets {
            let ev = &evs.iter().find(|e| e.0 == *len).unwrap().1;
            let mut parts = Vec::new();
            let run_ks: Vec<usize> = if kmax == 0 { vec![0] } else { ks.clone() };
            for &k in &run_ks {
                let last_k = k == kmax && settle;
                let r = ev.score(&rt, samples, k, -1.0, sp.buckets, last_k);
                if k == run_ks[0] {
                    parts.push(format!("\"n\": {}", jlist(&r.n, 0)));
                }
                parts.push(format!("\"K{k}\": {}, \"K{k}_nll\": {:.4}", jlist(&acc_of(&r), 4), r.nll));
                if last_k {
                    for l in 0..r.used.len() {
                        parts.push(format!(
                            "\"L{l}_energy\": {}, \"L{l}_fullE\": {}, \"L{l}_torque\": {}, \"L{l}_torque_worst\": {}, \"L{l}_rises\": {}, \"L{l}_norm_dev\": {:.3e}",
                            jlist(&r.energy[l], 5),
                            jlist(&r.lse[l], 5),
                            jlist(&r.torque[l], 5),
                            jlist(&r.torque_worst[l], 5),
                            jlist(&r.rises[l], 6),
                            r.norm_dev[l]
                        ));
                    }
                }
            }
            for &eps in &eps_list {
                let r = ev.score(&rt, samples, kmax, eps, sp.buckets, false);
                parts.push(format!(
                    "\"halt{eps}\": {}, \"halt{eps}_used\": {}, \"halt{eps}_used_by\": {}, \"halt{eps}_used_n\": {}",
                    jlist(&acc_of(&r), 4),
                    jlist(&r.used, 3),
                    jlist(&r.used_by.iter().zip(&r.used_n).map(|(a, n)| if *n > 0.0 { a / n } else { -1.0 }).collect::<Vec<_>>(), 3),
                    jlist(&r.used_n, 0)
                ));
            }
            cols.push(format!("\"{name}\": {{{}}}", parts.join(", ")));
        }
        let row = format!(
            "{{\"task\": \"{task}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"heads\": {}, \"ff\": {}, \"lr\": {lr}, \"steps\": {steps}, \"batch\": {batch}, \"params\": {n_params}, \"seed\": {seed}, \"train_passes\": {passes}, \"rp_min\": {rp_min}, \"per_window\": {per_window}, \"deep\": {}, \"deep_step\": {}, \"still\": {}, \"deep_rw\": {}, \"res_curr\": {curr}, \"bidir\": {}, \"nope\": {}, \"tgt_exp\": {}, \"double\": {}, \"cleanup\": {}, \"kref\": {}, \"bound\": {}, \"damp_pow\": {}, \"attr\": {}, \"train_nll\": {last:.4}, \"steps_per_second\": {:.1}, {}}}",
            cfg.model,
            cfg.dim,
            cfg.layers,
            env_or("LM_HEADS", 1usize),
            env_or("LM_FF", 0usize),
            env_or("LM_DEEP", 0usize),
            !round_in.is_empty(),
            env_or("LM_STILL", 0.0f64),
            env_or("LM_DEEP_RW", 0) == 1,
            env_or("LM_BIDIR", 0) == 1,
            env_or("LM_NOPE", 0) == 1,
            dbl,
            env_or("LM_DOUBLE", 0) == 1,
            env_or("LM_CLEANUP", if cfg.bind() { 1 } else { 0 }) == 1,
            env_or("LM_SETTLE_KREF", 0) == 1,
            env_or("LM_SETTLE_BOUND", 0) == 1,
            env_or("LM_DAMP_POW", 1.0f64),
            env_or("LM_ATTR", 0usize),
            steps as f64 / secs,
            cols.join(", ")
        );
        println!("{row}");
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{}/task_{task}_{tag}.jsonl", out_dir()))
            .unwrap();
        writeln!(file, "{row}").unwrap();
    }
}
