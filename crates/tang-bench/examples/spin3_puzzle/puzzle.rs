//! `puzzle` harness: grid puzzles (Sudoku, shortest-path mazes) with
//! non-causal attention, per-cell classification, loss on every cell, and a
//! weight-shared block looped with the input re-injected each round.
//!
//! One training graph = one *segment*: `rounds` applications of the block
//! stack starting from a carried state (a graph input), the loss on the
//! segment's last state, the backward through all rounds of the segment and
//! an AdamW step. Deep supervision = several segments per batch, the state
//! output of one fed (on the GPU, by a buffer swap, hence detached) into the
//! next; every segment is one optimizer step, as in HRM / TRM.
//! Evaluation runs a one-round forward program R times.
//!
//! Positions: learned row + column + box embeddings added to the token
//! embedding (both models; the transformer has no rotary tables here). The
//! SpinBlock keeps its frames as the running product of token rotors in
//! raster order (`PZ_FRAMES=0`), or identity frames (`PZ_FRAMES=1`, control).
use super::ir::{
    add_bias, ein, linear_nt, lit, rmsnorm, rope_block, select, spin_block, Ix, BIDIR, FRAME_MODE, PINS,
};
use super::pzdata::*;
use super::*;
use tang_bench::ir_model::ParamState;
use tang_compile::tensor::Monoid;
use tang::Scalar;
use tang_expr::ExprId;
use Ix::{C, D};

const OUT: &str = "/tmp/opencode/threads3/puzzle";

#[derive(Clone)]
struct Pz {
    task: String,
    side: usize,
    geo: Option<Geo>,
    vin: usize,
    vout: usize,
    spin: bool,
    dim: usize,
    layers: usize,
    heads: usize,
    fibers: usize,
    passes: usize,
    /// rounds per training segment
    rounds: usize,
    /// segments (optimizer steps) per batch
    segs: usize,
    /// each sample stops after its own 1..=rounds rounds
    rand: bool,
    wd: f64,
    ema: f64,
    emb_std: f64,
    frames: usize,
    /// each sample settles for its own 1..=passes steps (settling core)
    randk: bool,
}

impl Pz {
    fn t(&self) -> usize {
        self.side * self.side
    }

    fn from_env() -> Self {
        let task = std::env::var("PZ_TASK").unwrap_or_else(|_| "sudoku9".into());
        let (side, geo, vin, vout) = match task.as_str() {
            "sudoku4" => (4, Some(Geo { bh: 2, bw: 2 }), 5, 5),
            "sudoku6" => (6, Some(Geo { bh: 2, bw: 3 }), 7, 7),
            "sudoku9" | "extreme" => (9, Some(Geo { bh: 3, bw: 3 }), 10, 10),
            "maze" => (env_or("PZ_SIDE", 10), None, 4, 2),
            _ => panic!("PZ_TASK"),
        };
        let spin = std::env::var("PZ_MODEL").is_ok_and(|m| m == "spin");
        Pz {
            task,
            side,
            geo,
            vin,
            vout,
            spin,
            dim: env_or("PZ_DIM", 64),
            layers: env_or("PZ_LAYERS", 2),
            heads: env_or("PZ_HEADS", 4),
            fibers: env_or("PZ_FIBERS", 4),
            passes: env_or("PZ_PASSES", 2),
            rounds: env_or("PZ_ROUNDS", 1),
            segs: env_or("PZ_SEGS", 1),
            rand: env_or("PZ_RAND", 0) == 1,
            wd: env_or("PZ_WD", 0.0),
            ema: env_or("PZ_EMA", 0.0),
            emb_std: env_or("PZ_EMB", if spin { 0.12 } else { 0.5 }),
            frames: env_or("PZ_FRAMES", 0),
            randk: env_or("PZ_RANDK", 0) == 1,
        }
    }

    fn cfg(&self, seed: u64) -> Cfg {
        Cfg {
            model: if self.spin { "spin".into() } else { "rope".into() },
            dim: self.dim,
            layers: self.layers,
            fibers: self.fibers,
            passes: self.passes,
            seed,
            ns: env_or("LM_NS", 6),
            rand_passes: 0,
            vocab: self.vout,
        }
    }

    /// Initial weights in graph order.
    fn init(&self, seed: u64) -> Vec<Vec<f64>> {
        let cfg = self.cfg(seed);
        let base = cfg.init();
        let mut rng = Rng::new(7000 + seed);
        let mut normal = |len: usize, std: f64| -> Vec<f64> {
            (0..len)
                .map(|_| {
                    let u1 = ((rng.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
                    let u2 = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                    std * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
                })
                .collect()
        };
        let d = self.dim;
        let mut out = vec![
            normal(self.vin * d, self.emb_std),
            normal(self.side * d, self.emb_std),
            normal(self.side * d, self.emb_std),
            normal(self.side * d, self.emb_std),
        ];
        if !self.spin {
            out.push(vec![1.0; d]);
        }
        out.extend(base[1..].iter().cloned());
        out
    }
}

struct PzGraph {
    g: TensorGraph,
    tokens: TensorId,
    targets: TensorId,
    mask: TensorId,
    pos: [TensorId; 3],
    state_in: TensorId,
    count: Option<TensorId>,
    /// `[batch]`: settle steps of each sample (`PZ_RANDK=1`, training graph only)
    kcount: Option<TensorId>,
    params: Vec<TensorId>,
    logits: TensorId,
    loss: TensorId,
    state_out: TensorId,
    boundaries: Vec<TensorId>,
}

fn pz_forward(c: &Pz, b: usize, rounds: usize, rand: bool, train: bool) -> PzGraph {
    BIDIR.with(|x| x.set(true));
    FRAME_MODE.with(|x| x.set(c.frames));
    let (t, d) = (c.t(), c.dim);
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    let mask = g.input(&[b, t]);
    let pos = [g.input(&[b, t]), g.input(&[b, t]), g.input(&[b, t])];
    let state_in = g.input(&[b, t, d]);
    let count = rand.then(|| g.input(&[b]));
    let kcount = (train && c.randk).then(|| g.input(&[b]));
    let tok_emb = g.input(&[c.vin, d]);
    let pos_emb = [g.input(&[c.side, d]), g.input(&[c.side, d]), g.input(&[c.side, d])];
    let mut params = vec![tok_emb, pos_emb[0], pos_emb[1], pos_emb[2]];
    let mut e = g.gather(tok_emb, 0, tokens, false).unwrap();
    for k in 0..3 {
        let p = g.gather(pos_emb[k], 0, pos[k], false).unwrap();
        e = g.map(&[e, p], |a| a[0] + a[1]).unwrap();
    }
    let rms_out = (!c.spin).then(|| g.input(&[d]));
    params.extend(rms_out);
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let mut h = state_in;
    let mut stopped: Option<TensorId> = None;
    let mut declared: Vec<Vec<TensorId>> = Vec::new();
    let mut boundaries = Vec::new();
    let opts = c.cfg(1).opts();
    let refl = c.cfg(1).reflections();
    let ns = c.cfg(1).ns;
    for r in 0..rounds {
        // the input is re-injected every round
        let mut x = g.map(&[h, e], |a| a[0] + a[1]).unwrap();
        for l in 0..c.layers {
            PINS.with(|p| *p.borrow_mut() = (Vec::new(), (r > 0).then(|| (declared[l].clone(), 0))));
            let (out, w) = if c.spin {
                let (out, w, _) = spin_block(&mut g, x, c.fibers, c.passes, refl, ns, kcount, false, opts);
                (out, w)
            } else {
                rope_block(&mut g, x, None, None, c.heads)
            };
            if r == 0 {
                declared.push(PINS.with(|p| p.borrow().0.clone()));
                params.extend(w);
            }
            x = out;
        }
        PINS.with(|p| *p.borrow_mut() = (Vec::new(), None));
        h = match rms_out {
            Some(w) => rmsnorm(&mut g, x, w),
            None => x,
        };
        boundaries.push(h);
        stopped = Some(match (count, stopped) {
            (Some(cn), Some(prev)) => ein(
                &mut g,
                &[b, t, d],
                &[],
                &[(h, id3), (prev, id3), (cn, &[D(0)])],
                |a| select(a[2] - lit(r as f64 + 0.5), a[0], a[1]),
            ),
            _ => h,
        });
    }
    let state_out = stopped.unwrap();
    let vocab = c.vout;
    let w_head = g.input(&[vocab, d]);
    let b_head = g.input(&[vocab]);
    params.extend([w_head, b_head]);
    let logits = linear_nt(&mut g, state_out, w_head);
    let logits = add_bias(&mut g, logits, b_head);
    let id2: &[Ix] = &[D(0), D(1)];
    let top: &[Ix] = &[D(0), D(1), C(0)];
    let m = g.reduce(logits, 2, Monoid::max()).unwrap();
    let ex = ein(&mut g, &[b, t, vocab], &[], &[(logits, id3), (m, top)], |a| (a[0] - a[1]).exp());
    let sum = ein(&mut g, &[b, t], &[vocab], &[(ex, id3)], |a| a[0]);
    let class = g.iota(&[vocab], 0);
    let picked = ein(
        &mut g,
        &[b, t],
        &[vocab],
        &[(logits, id3), (targets, id2), (class, &[D(2)])],
        |a| {
            let off = a[2] - a[1];
            select(lit(0.5) - off * off, a[0], ExprId::ZERO)
        },
    );
    let nll = ein(&mut g, &[b, t], &[], &[(m, top), (sum, id2), (picked, id2)], |a| {
        a[0] + a[1].ln() - a[2]
    });
    let loss = ein(&mut g, &[1], &[b, t], &[(nll, &[D(1), D(2)]), (mask, &[D(1), D(2)])], |a| a[0] * a[1]);
    PzGraph { g, tokens, targets, mask, pos, state_in, count, kcount, params, logits, loss, state_out, boundaries }
}

struct PzTrain {
    f: PzGraph,
    states: Vec<ParamState>,
    /// `(ema in, ema out)` per weight
    emas: Vec<(TensorId, TensorId)>,
    hyper: TensorId,
}

fn pz_train(c: &Pz, b: usize, beta1: f64, beta2: f64) -> PzTrain {
    let mut f = pz_forward(c, b, c.rounds, c.rand, true);
    let wrt: Vec<TensorId> = f.params.iter().chain(&f.boundaries).copied().collect();
    let mut grads = f.g.backward(f.loss, &wrt).unwrap();
    let db = grads.split_off(f.params.len());
    f.boundaries.extend(db);
    let g = &mut f.g;
    let hyper = g.input(&[3]);
    let mut states = Vec::new();
    let mut emas = Vec::new();
    for (&p, &gr) in f.params.iter().zip(&grads) {
        let shape: Vec<usize> = g.shape(p).iter().map(|d| d.n()).collect();
        let (m, v) = (g.input(&shape), g.input(&shape));
        let id: Vec<Ix> = (0..shape.len()).map(D).collect();
        let m2 = g.map(&[m, gr], |x| x[0] * lit(beta1) + x[1] * lit(1.0 - beta1)).unwrap();
        let v2 = g.map(&[v, gr], |x| x[0] * lit(beta2) + x[1] * x[1] * lit(1.0 - beta2)).unwrap();
        // decoupled weight decay on matrices only
        let wd = if shape.len() >= 2 { c.wd } else { 0.0 };
        let p2 = ein(
            g,
            &shape,
            &[],
            &[(p, &id), (m2, &id), (v2, &id), (hyper, &[C(0)]), (hyper, &[C(1)]), (hyper, &[C(2)])],
            |x| x[0] - x[5] * ((x[1] / x[3]) / ((x[2] / x[4]).sqrt() + lit(1e-8)) + lit(wd) * x[0]),
        );
        if c.ema > 0.0 {
            let e = g.input(&shape);
            let e2 = g.map(&[e, p2], |x| x[0] * lit(c.ema) + x[1] * lit(1.0 - c.ema)).unwrap();
            emas.push((e, e2));
        }
        states.push(ParamState { p, m, v, p2, m2, v2 });
    }
    PzTrain { f, states, emas, hyper }
}

/// Row, column and box index of every cell.
fn positions(c: &Pz, b: usize) -> [Vec<f32>; 3] {
    let n = c.side;
    let mut out = [vec![], vec![], vec![]];
    for _ in 0..b {
        for i in 0..n * n {
            let (r, col) = (i / n, i % n);
            out[0].push(r as f32);
            out[1].push(col as f32);
            // mazes have no boxes: a coarse 3x3-block index, capped
            let bx = match c.geo {
                Some(geo) => geo.boxid(r, col),
                None => ((r / 4) * 3 + col / 4).min(n - 1),
            };
            out[2].push(bx as f32);
        }
    }
    out
}

fn inputs(g: &TensorGraph, set: &[(TensorId, Vec<f64>)]) -> Vec<Vec<f64>> {
    inputs_of(g, set)
}

fn base_set(c: &Pz, f: &PzGraph, b: usize, params: &[Vec<f64>]) -> Vec<(TensorId, Vec<f64>)> {
    assert_eq!(f.params.len(), params.len(), "weight count");
    let mut set: Vec<(TensorId, Vec<f64>)> = f.params.iter().copied().zip(params.iter().cloned()).collect();
    let pos = positions(c, b);
    for k in 0..3 {
        set.push((f.pos[k], pos[k].iter().map(|&v| v as f64).collect()));
    }
    set.push((f.mask, vec![1.0 / (b * c.t()) as f64; b * c.t()]));
    set
}

/// Difficulty buckets (upper bounds, inclusive) per task.
fn buckets(c: &Pz) -> Vec<u32> {
    let s: String = std::env::var("PZ_BUCKETS").unwrap_or_else(|_| {
        match c.task.as_str() {
            "maze" => format!("{},{},{}", c.side, 2 * c.side, 100000),
            "extreme" => "5,20,50,100000".into(),
            _ => "0,2,8,100000".into(),
        }
    });
    s.split(',').map(|v| v.parse().unwrap()).collect()
}

struct Evaler {
    f: PzGraph,
    prog: Program,
    couts: Vec<TensorId>,
    b: usize,
    /// from the last `score` with `track`: per puzzle `(bucket, last round whose
    /// answer grid changed, first round with the right grid or 0, right at the end)`
    track: bool,
    halts: Vec<(usize, usize, usize, bool)>,
}

/// Per evaluated round count: `[cell hits, cells, exact, puzzles]` overall and per bucket.
type Tally = Vec<Vec<[f64; 4]>>;

impl Evaler {
    fn new(rt: &Runtime, c: &Pz, params: &[Vec<f64>], b: usize) -> Self {
        let f = pz_forward(c, b, 1, false, false);
        let ins = inputs(&f.g, &base_set(c, &f, b, params));
        let outs = vec![f.logits, f.state_out, f.loss];
        let (prog, couts) = compile(rt, &f.g, &outs, &[], &ins);
        Self { f, prog, couts, b, track: false, halts: Vec::new() }
    }

    fn load(&self, rt: &Runtime, params: &[Vec<f32>]) {
        for (&p, v) in self.f.params.iter().zip(params) {
            self.prog.write(rt, self.prog.input(input_index(&self.f.g, p)), v);
        }
    }

    fn score(&mut self, rt: &Runtime, c: &Pz, set: &[Puzzle], rlist: &[usize]) -> Tally {
        let (b, t, v) = (self.b, c.t(), c.vout);
        let bk = buckets(c);
        let inp = |p: &Program, x: TensorId| p.input(input_index(&self.f.g, x));
        let (tok, tgt, st) = (inp(&self.prog, self.f.tokens), inp(&self.prog, self.f.targets), inp(&self.prog, self.f.state_in));
        let mut tally: Tally = vec![vec![[0.0; 4]; bk.len() + 1]; rlist.len()];
        let zero = vec![0.0f32; b * t * c.dim];
        let rmax = *rlist.iter().max().unwrap();
        self.halts.clear();
        for chunk in set.chunks(b) {
            let mut prev = vec![usize::MAX; b * t];
            let mut last = vec![0usize; b];
            let mut first = vec![0usize; b];
            let mut right = vec![false; b];
            let mut x = vec![0.0f32; b * t];
            let mut y = vec![0.0f32; b * t];
            for (i, p) in chunk.iter().enumerate() {
                for j in 0..t {
                    x[i * t + j] = p.x[j] as f32;
                    y[i * t + j] = p.y[j] as f32;
                }
            }
            self.prog.write(rt, tok, &x);
            self.prog.write(rt, tgt, &y);
            self.prog.write(rt, st, &zero);
            for r in 1..=rmax {
                self.prog.run(rt);
                let listed = rlist.iter().position(|&q| q == r);
                if listed.is_some() || self.track {
                    let logits = self.prog.read(rt, self.couts[0]);
                    for (i, p) in chunk.iter().enumerate() {
                        let (mut hit, mut cells, mut all) = (0.0, 0.0, true);
                        for j in 0..t {
                            let row = &logits[(i * t + j) * v..(i * t + j + 1) * v];
                            let mut best = 0;
                            for (k, val) in row.iter().enumerate() {
                                if *val > row[best] {
                                    best = k;
                                }
                            }
                            let ok = row.iter().all(|q| q.is_finite()) && best == p.y[j] as usize;
                            all &= ok;
                            if prev[i * t + j] != best {
                                prev[i * t + j] = best;
                                last[i] = r;
                            }
                            // Sudoku: cell accuracy over the blank cells only
                            if c.geo.is_none() || p.x[j] == 0 {
                                hit += ok as u8 as f64;
                                cells += 1.0;
                            }
                        }
                        if all && first[i] == 0 {
                            first[i] = r;
                        }
                        right[i] = all;
                        let Some(ri) = listed else { continue };
                        let bi = bk.iter().position(|&u| p.diff <= u).unwrap_or(bk.len() - 1);
                        for slot in [0, bi + 1] {
                            let s = &mut tally[ri][slot];
                            s[0] += hit;
                            s[1] += cells;
                            s[2] += all as u8 as f64;
                            s[3] += 1.0;
                        }
                    }
                }
                self.prog.swap(st, self.couts[1]);
            }
            if self.track {
                for (i, p) in chunk.iter().enumerate() {
                    let bi = bk.iter().position(|&u| p.diff <= u).unwrap_or(bk.len() - 1);
                    self.halts.push((bi, last[i], first[i], right[i]));
                }
            }
        }
        tally
    }
}

/// Rounds until the answer grid stops changing, per difficulty bucket.
fn fmt_halts(c: &Pz, h: &[(usize, usize, usize, bool)], rmax: usize) -> String {
    let bk = buckets(c);
    let mean = |v: Vec<usize>| v.iter().sum::<usize>() as f64 / v.len().max(1) as f64;
    let rows: Vec<String> = (0..=bk.len()).map(|s| {
        let v: Vec<_> = h.iter().filter(|q| s == 0 || q.0 == s - 1).collect();
        let solved: Vec<_> = v.iter().filter(|q| q.3).collect();
        let name = if s == 0 { "all".to_string() } else { format!("le{}", bk[s - 1]) };
        format!(
            "{{\"bucket\": \"{name}\", \"n\": {}, \"last_change\": {:.3}, \"changing_at_end\": {}, \"n_solved\": {}, \"last_change_solved\": {:.3}, \"first_right_solved\": {:.3}}}",
            v.len(), mean(v.iter().map(|q| q.1).collect()), v.iter().filter(|q| q.1 == rmax).count(),
            solved.len(), mean(solved.iter().map(|q| q.1).collect()), mean(solved.iter().map(|q| q.2).collect())
        )
    }).collect();
    format!("[{}]", rows.join(", "))
}

fn make_sets(c: &Pz) -> (Vec<Puzzle>, Vec<Puzzle>, Vec<Puzzle>) {
    let n_train: usize = env_or("PZ_TRAIN_N", 20000);
    let n_val: usize = env_or("PZ_VAL_N", 512);
    let n_test: usize = env_or("PZ_TEST_N", 2048);
    let t0 = Instant::now();
    let (mut train, val, test);
    if c.task == "extreme" {
        let dir = std::env::var("PZ_DIR").unwrap_or_else(|_| "/mnt/data/scratch/puzzles/sudoku-extreme".into());
        // 3,831,994 train rows and 422,786 test rows: evenly spaced subsets
        train = sudoku_csv(&format!("{dir}/train.csv"), (3_831_994 / n_train).max(1), n_train);
        let all = sudoku_csv(&format!("{dir}/test.csv"), (422_786 / (n_val + n_test)).max(1), n_val + n_test);
        val = all.iter().step_by(all.len() / n_val).take(n_val).cloned().collect::<Vec<_>>();
        let vh: std::collections::HashSet<u64> = val.iter().map(|p| hash(&p.x)).collect();
        test = all.into_iter().filter(|p| !vh.contains(&hash(&p.x))).collect::<Vec<_>>();
    } else {
        let givens: usize = env_or("PZ_GIVENS", 0);
        let givens_hi: usize = env_or("PZ_GIVENS_HI", givens);
        let extra: usize = env_or("PZ_MAZE_EXTRA", c.side);
        let min_len: usize = env_or("PZ_MAZE_MIN", 2);
        let make = |seed: u64, n: usize| -> Vec<Puzzle> {
            let mut rng = Rng::new(seed);
            (0..n)
                .map(|_| match c.geo {
                    Some(geo) => {
                        let gv = givens + rnd(&mut rng, givens_hi - givens + 1);
                        sudoku_gen(geo, &mut rng, gv)
                    }
                    None => maze_gen(c.side, &mut rng, extra, min_len),
                })
                .collect()
        };
        train = make(11, n_train);
        val = make(12, n_val);
        test = make(13, n_test);
    }
    // held-out puzzles never appear in training (by hash of the input grid)
    let held: std::collections::HashSet<u64> = val.iter().chain(&test).map(|p| hash(&p.x)).collect();
    let before = train.len();
    train.retain(|p| !held.contains(&hash(&p.x)));
    let mut seen = std::collections::HashSet::new();
    train.retain(|p| seen.insert(hash(&p.x)));
    let mut d: Vec<u32> = test.iter().map(|p| p.diff).collect();
    d.sort();
    let q = |f: f64| d[((d.len() - 1) as f64 * f) as usize];
    let blanks = test.iter().map(|p| p.x.iter().filter(|&&v| v == 0).count()).sum::<usize>() as f64 / test.len() as f64;
    println!(
        "data {}: train {} (dropped {} held-out or duplicate), val {}, test {}; test difficulty quantiles 10/50/90/max {} {} {} {}; mean zero-token cells {:.1}; {:.1}s",
        c.task,
        train.len(),
        before - train.len(),
        val.len(),
        test.len(),
        q(0.1),
        q(0.5),
        q(0.9),
        q(1.0),
        blanks,
        t0.elapsed().as_secs_f64()
    );
    (train, val, test)
}

fn fmt_tally(c: &Pz, rlist: &[usize], tally: &Tally) -> String {
    let bk = buckets(c);
    let mut rows = Vec::new();
    for (ri, r) in rlist.iter().enumerate() {
        let mut cols = vec![format!("\"rounds\": {r}")];
        for (s, slot) in tally[ri].iter().enumerate() {
            let name = if s == 0 { "all".to_string() } else { format!("le{}", bk[s - 1]) };
            cols.push(format!(
                "\"cell_{name}\": {:.4}, \"exact_{name}\": {:.4}, \"n_{name}\": {}",
                slot[0] / slot[1].max(1.0),
                slot[2] / slot[3].max(1.0),
                slot[3]
            ));
        }
        rows.push(format!("{{{}}}", cols.join(", ")));
    }
    format!("[{}]", rows.join(", "))
}

pub fn run() {
    let c = Pz::from_env();
    if env_or("PZ_CHECK", 0) == 1 {
        return check(&c);
    }
    if env_or("PZ_PROFILE", 0) == 1 {
        return profile(&c);
    }
    if env_or("PZ_DATA_ONLY", 0) == 1 {
        make_sets(&c);
        return;
    }
    let tag = std::env::var("PZ_TAG").unwrap_or_else(|_| "x".into());
    let steps: usize = env_or("PZ_STEPS", 2000);
    let batch: usize = env_or("PZ_BATCH", 64);
    let lr: f64 = env_or("PZ_LR", 0.001);
    let warm: usize = env_or("PZ_WARMUP", 200);
    let aug = env_or("PZ_AUG", 1) == 1;
    // 0: a fresh shuffle every time; n: each puzzle has n fixed shuffles (public setup: 1000)
    let aug_n: usize = env_or("PZ_AUG_N", 0);
    let evals: usize = env_or("PZ_EVALS", 5);
    let seeds: Vec<u64> = std::env::var("PZ_SEEDS").unwrap_or_else(|_| "1".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let rlist: Vec<usize> = std::env::var("PZ_REVAL").unwrap_or_else(|_| "1,2,4,8,16,32".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let (beta1, beta2) = (0.9f64, env_or("PZ_BETA2", 0.999f64));
    let (t, d) = (c.t(), c.dim);

    let (train, val, test) = make_sets(&c);
    let init = c.init(1);
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!(
        "task {} model {} dim {} layers {} rounds {} segs {} rand {} params {n_params}",
        c.task,
        if c.spin { "spin" } else { "rope" },
        d,
        c.layers,
        c.rounds,
        c.segs,
        c.rand
    );
    let rt = cuda();
    let step = pz_train(&c, batch, beta1, beta2);
    let f = &step.f;
    let mut outs = vec![f.loss, f.state_out];
    outs.extend(step.states.iter().map(|s| s.p2));
    outs.extend(step.states.iter().map(|s| s.m2));
    outs.extend(step.states.iter().map(|s| s.v2));
    outs.extend(step.emas.iter().map(|e| e.1));
    let ins = inputs(&f.g, &base_set(&c, f, batch, &init));
    let (mut prog, couts) = compile(&rt, &f.g, &outs, &f.boundaries, &ins);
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
    let eb: usize = env_or("PZ_EVAL_BATCH", 128);
    let mut ev = Evaler::new(&rt, &c, &init, eb);
    // the same weights with more passes per block at test time (`PZ_EVAL_PASSES=4,8,..`)
    let kp: Vec<usize> = std::env::var("PZ_EVAL_PASSES").map(|s| s.split(',').map(|v| v.parse().unwrap()).collect()).unwrap_or_default();
    let mut ev_k: Vec<(usize, Evaler)> = kp
        .iter()
        .map(|&k| {
            let mut ck = c.clone();
            ck.passes = k;
            (k, Evaler::new(&rt, &ck, &init, eb))
        })
        .collect();

    for &seed in &seeds {
        let mut init = c.init(seed);
        // PZ_LOAD=<w_*.bin> with PZ_STEPS=0: evaluate saved weights
        if let Ok(path) = std::env::var("PZ_LOAD") {
            let raw = std::fs::read(&path).expect("weights");
            assert_eq!(raw.len(), 4 * n_params, "weight file size");
            let mut vals = raw.chunks(4).map(|q| f32::from_le_bytes(q.try_into().unwrap()) as f64);
            for p in init.iter_mut() {
                p.iter_mut().for_each(|v| *v = vals.next().unwrap());
            }
        }
        for (i, (s, p0)) in step.states.iter().zip(&init).enumerate() {
            let p0: Vec<f32> = p0.iter().map(|&v| v as f32).collect();
            let zero = vec![0.0f32; p0.len()];
            prog.write(&rt, input(&prog, s.p), &p0);
            prog.write(&rt, input(&prog, s.m), &zero);
            prog.write(&rt, input(&prog, s.v), &zero);
            if let Some(e) = step.emas.get(i) {
                prog.write(&rt, input(&prog, e.0), &p0);
            }
        }
        let read_params = |prog: &Program, rt: &Runtime| -> Vec<Vec<f32>> {
            (0..n)
                .map(|i| match step.emas.get(i) {
                    Some(e) => prog.read(rt, input(prog, e.0)),
                    None => prog.read(rt, input(prog, step.states[i].p)),
                })
                .collect()
        };
        let mut rng = Rng::new(900 + seed);
        let t0 = Instant::now();
        let (mut x, mut y) = (vec![0.0f32; batch * t], vec![0.0f32; batch * t]);
        let zero_state = vec![0.0f32; batch * t * d];
        let mut running = (0.0f64, 0.0f64);
        let log = (steps / evals).max(1);
        let mut curve = Vec::new();
        let mut s = 0usize;
        let mut eval_time = 0.0f64;
        while s < steps {
            for bi in 0..batch {
                let idx = rnd(&mut rng, train.len());
                let p = &train[idx];
                let mut fixed = (aug && aug_n > 0).then(|| {
                    let mut q = Rng::new(1 + (idx * aug_n + rnd(&mut rng, aug_n)) as u64 * 0x9E37_79B9);
                    q.next_u64();
                    q
                });
                let rng = fixed.as_mut().unwrap_or(&mut rng);
                let p = match (aug, c.geo) {
                    (false, _) => p.clone(),
                    (true, Some(geo)) => sudoku_aug(geo, rng, p),
                    (true, None) => maze_aug(c.side, rng, p),
                };
                for j in 0..t {
                    x[bi * t + j] = p.x[j] as f32;
                    y[bi * t + j] = p.y[j] as f32;
                }
            }
            prog.write(&rt, tok, &x);
            prog.write(&rt, tgt, &y);
            prog.write(&rt, st, &zero_state);
            for seg in 0..c.segs {
                if s >= steps {
                    break;
                }
                if let Some(kc) = kcnt {
                    let k: Vec<f32> = (0..batch).map(|_| 1.0 + rnd(&mut rng, c.passes) as f32).collect();
                    prog.write(&rt, kc, &k);
                }
                if let Some(cnt) = cnt {
                    let k: Vec<f32> = (0..batch).map(|_| 1.0 + rnd(&mut rng, c.rounds) as f32).collect();
                    prog.write(&rt, cnt, &k);
                }
                let w = ((s + 1) as f64 / warm as f64).min(1.0);
                let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
                let lr_t = lr * w * (0.05 + 0.95 * cos);
                let ti = s as i32 + 1;
                prog.write(&rt, hyper, &[(1.0 - beta1.powi(ti)) as f32, (1.0 - beta2.powi(ti)) as f32, lr_t as f32]);
                prog.run(&rt);
                if (s + 1) % 10 == 0 {
                    let l = prog.read(&rt, couts[0])[0] as f64;
                    if seg + 1 == c.segs || c.segs == 1 {
                        running.0 += l;
                        running.1 += 1.0;
                    }
                }
                for &(old, new) in &swaps {
                    prog.swap(old, new);
                }
                prog.swap(st, couts[1]);
                s += 1;
                if s % log == 0 && s < steps {
                    let te = Instant::now();
                    ev.load(&rt, &read_params(&prog, &rt));
                    let tl = ev.score(&rt, &c, &val, &rlist);
                    eval_time += te.elapsed().as_secs_f64();
                    let line: Vec<String> = rlist
                        .iter()
                        .enumerate()
                        .map(|(i, r)| format!("R{r} {:.3}/{:.3}", tl[i][0][0] / tl[i][0][1], tl[i][0][2] / tl[i][0][3]))
                        .collect();
                    println!(
                        "seed {seed} step {s} train_loss(last seg) {:.4} val cell/exact {} elapsed {:.0}s",
                        running.0 / running.1.max(1.0),
                        line.join(" "),
                        t0.elapsed().as_secs_f64()
                    );
                    curve.push(format!("{{\"step\": {s}, \"val\": {}}}", fmt_tally(&c, &rlist, &tl)));
                    running = (0.0, 0.0);
                }
            }
        }
        rt.sync();
        let secs = t0.elapsed().as_secs_f64() - eval_time;
        ev.load(&rt, &read_params(&prog, &rt));
        let tv = ev.score(&rt, &c, &val, &rlist);
        ev.track = true;
        let tt = ev.score(&rt, &c, &test, &rlist);
        ev.track = false;
        let halts = fmt_halts(&c, &ev.halts, *rlist.iter().max().unwrap());
        let bytes: Vec<u8> = read_params(&prog, &rt).iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{OUT}/w_{}_{tag}_{seed}.bin", c.task), bytes).unwrap();
        let mut by_k = Vec::new();
        for (k, e) in ev_k.iter_mut() {
            e.load(&rt, &read_params(&prog, &rt));
            let tk = e.score(&rt, &c, &test, &rlist);
            let line: Vec<String> = rlist
                .iter()
                .enumerate()
                .map(|(i, r)| format!("R{r} {:.3}/{:.3}", tk[i][0][0] / tk[i][0][1], tk[i][0][2] / tk[i][0][3]))
                .collect();
            println!("seed {seed} test with {k} passes per block: {}", line.join(" "));
            by_k.push(format!("{{\"passes\": {k}, \"test\": {}}}", fmt_tally(&c, &rlist, &tk)));
        }
        let line: Vec<String> = rlist
            .iter()
            .enumerate()
            .map(|(i, r)| format!("R{r} {:.3}/{:.3}", tt[i][0][0] / tt[i][0][1], tt[i][0][2] / tt[i][0][3]))
            .collect();
        println!("seed {seed} FINAL test cell/exact {}  ({:.1} steps/s, {:.0}s)", line.join(" "), steps as f64 / secs, secs);
        let row = format!(
            "{{\"task\": \"{}\", \"side\": {}, \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {d}, \"layers\": {}, \"heads\": {}, \"fibers\": {}, \"passes\": {}, \"ff\": {}, \"ff_hidden\": {}, \"frames\": {}, \"rounds\": {}, \"segs\": {}, \"rand\": {}, \"lr\": {lr}, \"wd\": {}, \"ema\": {}, \"steps\": {steps}, \"batch\": {batch}, \"train_n\": {}, \"aug\": {aug}, \"params\": {n_params}, \"seed\": {seed}, \"train_loss\": {:.4}, \"steps_per_second\": {:.1}, \"train_seconds\": {:.0}, \"val\": {}, \"test\": {}, \"aug_n\": {aug_n}, \"halts\": {halts}, \"test_by_passes\": [{}], \"settle\": {}, \"randk\": {}, \"curve\": [{}]}}",
            c.task,
            c.side,
            if c.spin { "spin" } else { "rope" },
            c.layers,
            c.heads,
            c.fibers,
            c.passes,
            env_or("LM_FF", 0usize),
            env_or("LM_FF_HIDDEN", 24usize),
            c.frames,
            c.rounds,
            c.segs,
            c.rand,
            c.wd,
            c.ema,
            train.len(),
            running.0 / running.1.max(1.0),
            steps as f64 / secs,
            secs,
            fmt_tally(&c, &rlist, &tv),
            fmt_tally(&c, &rlist, &tt),
            by_k.join(", "),
            env_or("LM_SETTLE", 0usize),
            c.randk,
            curve.join(", ")
        );
        std::fs::write(format!("{OUT}/pz_{}_{tag}_{seed}.json", c.task), &row).unwrap();
    }
}

/// The f64 interpreter against the CUDA programs on a tiny configuration:
/// two chained forward rounds (logits, carried state) and one training
/// segment (loss, every updated weight).
fn check(c: &Pz) {
    let b = 2;
    let (t, d) = (c.t(), c.dim);
    let rt = cuda();
    let init = c.init(1);
    let mut rng = Rng::new(5);
    let ps: Vec<Puzzle> = (0..b)
        .map(|_| match c.geo {
            Some(geo) => sudoku_gen(geo, &mut rng, 0),
            None => maze_gen(c.side, &mut rng, c.side, 2),
        })
        .collect();
    let x: Vec<f64> = ps.iter().flat_map(|p| p.x.iter().map(|&v| v as f64)).collect();
    let y: Vec<f64> = ps.iter().flat_map(|p| p.y.iter().map(|&v| v as f64)).collect();
    let diff = |a: &[f64], b: &[f32]| a.iter().zip(b).map(|(p, q)| (p - *q as f64).abs()).fold(0.0, f64::max);

    // forward, two rounds chained through the state
    let f = pz_forward(c, b, 1, false, false);
    let mut set = base_set(c, &f, b, &init);
    set.push((f.tokens, x.clone()));
    set.push((f.targets, y.clone()));
    let ins = inputs(&f.g, &set);
    let outs = vec![f.logits, f.state_out, f.loss];
    let ref1 = f.g.eval(&ins, &outs);
    let mut set2 = set.clone();
    set2.push((f.state_in, ref1[1].clone()));
    let ref2 = f.g.eval(&inputs(&f.g, &set2), &outs);
    let (mut prog, couts) = compile(&rt, &f.g, &outs, &[], &ins);
    prog.run(&rt);
    let l1 = prog.read(&rt, couts[0]);
    prog.swap(prog.input(input_index(&f.g, f.state_in)), couts[1]);
    prog.run(&rt);
    let l2 = prog.read(&rt, couts[0]);
    let norm = ref2[1].chunks(d / c.fibers.max(1)).map(|v| v.iter().map(|q| q * q).sum::<f64>().sqrt()).fold((f64::MAX, 0.0f64), |a, q| (a.0.min(q), a.1.max(q)));
    println!(
        "check forward: max |logit diff| round 1 {:.2e}, round 2 {:.2e} (logit scale {:.2}); loss interp {:.6} cuda {:.6}; fiber norms of the state in [{:.6}, {:.6}]",
        diff(&ref1[0], &l1),
        diff(&ref2[0], &l2),
        ref1[0].iter().fold(0.0f64, |a, q| a.max(q.abs())),
        ref2[2][0],
        prog.read(&rt, couts[2])[0],
        norm.0,
        norm.1
    );

    // one training segment
    let step = pz_train(c, b, 0.9, 0.999);
    let f = &step.f;
    let mut set = base_set(c, f, b, &init);
    set.push((f.tokens, x));
    set.push((f.targets, y));
    set.push((step.hyper, vec![0.1, 0.001, 0.01]));
    if let Some(kc) = f.kcount {
        set.push((kc, (0..b).map(|i| 1.0 + (i % c.passes) as f64).collect()));
    }
    if let Some(cn) = f.count {
        set.push((cn, (0..b).map(|i| 1.0 + (i % c.rounds) as f64).collect()));
    }
    let ins = inputs(&f.g, &set);
    let mut outs = vec![f.loss];
    outs.extend(step.states.iter().map(|s| s.p2));
    let t0 = Instant::now();
    let reference = f.g.eval(&ins, &outs);
    println!("interpreter train step: {:.1}s", t0.elapsed().as_secs_f64());
    let (prog, couts) = compile(&rt, &f.g, &outs, &f.boundaries, &ins);
    prog.run(&rt);
    let mut worst = (0.0f64, 0usize);
    let mut moved = 0.0f64;
    for i in 0..step.states.len() {
        let got = prog.read(&rt, couts[1 + i]);
        let e = diff(&reference[1 + i], &got);
        if e > worst.0 {
            worst = (e, i);
        }
        moved = moved.max(reference[1 + i].iter().zip(&init[i]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
    }
    println!(
        "check train (rounds {} rand {}): loss interp {:.6} cuda {:.6}; worst |updated weight diff| {:.2e} (weight {} of {}); largest update {:.2e} (lr 0.01)",
        c.rounds,
        c.rand,
        reference[0][0],
        prog.read(&rt, couts[0])[0],
        worst.0,
        worst.1,
        step.states.len(),
        moved
    );
    let _ = t;
}

/// `PZ_PROFILE=1`: where a training step's time goes. Writes
/// `prof_<PZ_TAG>.json`: host time to launch every kernel, wall time of a
/// step, and the time of each kernel run alone (min over repeats, minus an
/// empty sync), grouped by canonical source.
fn profile(c: &Pz) {
    use tang_compile::tensor::wgsl::canonical_source;
    let tag = std::env::var("PZ_TAG").unwrap_or_else(|_| "x".into());
    let batch: usize = env_or("PZ_BATCH", 64);
    let reps: usize = env_or("PZ_PROFILE_REPS", 8);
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
    let ps: Vec<Puzzle> = (0..batch).map(|_| match c.geo {
        Some(geo) => sudoku_gen(geo, &mut rng, geo.n() * geo.n() / 2),
        None => maze_gen(c.side, &mut rng, c.side, 2),
    }).collect();
    set.push((f.tokens, ps.iter().flat_map(|p| p.x.iter().map(|&v| v as f64)).collect()));
    set.push((f.targets, ps.iter().flat_map(|p| p.y.iter().map(|&v| v as f64)).collect()));
    set.push((step.hyper, vec![0.1, 0.001, 0.0]));
    let ins = inputs(&f.g, &set);
    let (prog, _) = compile(&rt, &f.g, &outs, &f.boundaries, &ins);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for _ in 0..3 {
        prog.run(&rt);
    }
    rt.sync();
    let (mut launch, mut wall) = (f64::MAX, f64::MAX);
    let mut walls = Vec::new();
    for _ in 0..(4 * reps).max(1) {
        let t0 = Instant::now();
        prog.run(&rt);
        launch = launch.min(ms(t0));
        rt.sync();
        walls.push(ms(t0));
        wall = wall.min(ms(t0));
    }
    walls.sort_by(f64::total_cmp);
    let order = prog.order().to_vec();
    let mut alone = vec![f64::MAX; order.len()];
    let mut empty = f64::MAX;
    for _ in 0..reps {
        for (n, &i) in order.iter().enumerate() {
            let t0 = Instant::now();
            prog.run_kernel(&rt, i);
            rt.sync();
            alone[n] = alone[n].min(ms(t0));
            let t1 = Instant::now();
            rt.sync();
            empty = empty.min(ms(t1));
        }
    }
    let mut groups: std::collections::HashMap<String, (usize, f64, u32)> = Default::default();
    // the compiled kernels again, for their sources
    let (cg, couts) = compile_with_barriers(&f.g, &outs, &f.boundaries);
    let wp = cg.to_cuda_with(&couts, false);
    for (n, &i) in order.iter().enumerate() {
        let k = &wp.kernels[i];
        let e = groups.entry(canonical_source(&k.source)).or_insert((0, 0.0, k.points));
        e.0 += 1;
        e.1 += alone[n] - empty;
    }
    if env_or("PZ_PROFILE_DUMP", 0) == 1 {
        let mut o = String::new();
        for (n, &i) in order.iter().enumerate() {
            let k = &wp.kernels[i];
            o += &format!("@@@ {n} points {} count {} wg {} reads {:?}\n{}\n", k.points, k.count, k.workgroup_size, k.reads, k.source);
        }
        std::fs::write(format!("{OUT}/kern_{tag}.txt"), o).unwrap();
        return;
    }
    let sum: f64 = alone.iter().map(|a| a - empty).sum();
    let tiny = order.iter().filter(|&&i| wp.kernels[i].points <= 4096).count();
    let mut g: Vec<_> = groups.into_iter().collect();
    g.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    println!(
        "{tag}: kernels {} distinct {} with <=4096 points {tiny}; launch {launch:.2} ms, step wall min {wall:.2} median {:.2} ms, sum of kernels alone {sum:.2} ms",
        order.len(), g.len(), walls[walls.len() / 2]
    );
    let rows: Vec<String> = g.iter().take(25).map(|(_, (n, t, p))| format!("{{\"count\": {n}, \"points\": {p}, \"ms\": {t:.3}}}")).collect();
    for (src, (n, t, p)) in g.iter().take(env_or("PZ_PROFILE_SRC", 0)) {
        println!("--- {n} kernels, {p} points, {t:.3} ms\n{src}");
    }
    std::fs::write(format!("{OUT}/prof_{tag}.json"), format!(
        "{{\"tag\": \"{tag}\", \"task\": \"{}\", \"batch\": {batch}, \"kernels\": {}, \"distinct\": {}, \"kernels_le4096_points\": {tiny}, \"launch_ms\": {launch:.3}, \"step_ms_min\": {wall:.3}, \"step_ms_median\": {:.3}, \"kernels_alone_sum_ms\": {sum:.3}, \"top\": [{}]}}",
        c.task, order.len(), g.len(), walls[walls.len() / 2], rows.join(", "))).unwrap();
}
