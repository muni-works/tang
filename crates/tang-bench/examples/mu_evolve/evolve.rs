//! Day protocol, arms, selftests and tau1 tuning (PREREG sec. 4-9).

use super::*;

fn ensure_dir(p: &str) {
    let _ = std::fs::create_dir_all(p);
}

/// CPU logits `E h` for several hidden vectors, split over 4 threads.
fn logits_cpu(hs: &[Vec<f32>], emb: &[f32]) -> Vec<Vec<f32>> {
    let nthreads = 4;
    let chunk = V.div_ceil(nthreads);
    let mut out = vec![vec![0f32; V]; hs.len()];
    let parts: Vec<Vec<Vec<f32>>> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..nthreads)
            .map(|ti| {
                sc.spawn(move || {
                    let lo = ti * chunk;
                    let hi = ((ti + 1) * chunk).min(V);
                    hs.iter()
                        .map(|h| {
                            (lo..hi)
                                .map(|v| {
                                    let e = &emb[v * D..(v + 1) * D];
                                    let mut s = 0f32;
                                    for k in 0..D {
                                        s += e[k] * h[k];
                                    }
                                    s
                                })
                                .collect::<Vec<f32>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (ti, part) in parts.into_iter().enumerate() {
        let lo = ti * chunk;
        for (i, p) in part.into_iter().enumerate() {
            out[i][lo..lo + p.len()].copy_from_slice(&p);
        }
    }
    out
}

/// Max |logit_a - logit_b| over all vocab entries for every position of the given hiddens.
fn max_logit_diff(ha: &[f32], hb: &[f32], ea: &[f32], eb: &[f32]) -> (f64, f64) {
    let n = ha.len() / D;
    let mut mh = 0f64;
    for i in 0..ha.len() {
        mh = mh.max((ha[i] - hb[i]).abs() as f64);
    }
    let mut ml = 0f64;
    for c in (0..n).step_by(64) {
        let hi = (c + 64).min(n);
        let a: Vec<Vec<f32>> = (c..hi).map(|t| ha[t * D..(t + 1) * D].to_vec()).collect();
        let b: Vec<Vec<f32>> = (c..hi).map(|t| hb[t * D..(t + 1) * D].to_vec()).collect();
        let la = logits_cpu(&a, ea);
        let lb = logits_cpu(&b, eb);
        for (x, y) in la.iter().zip(&lb) {
            for v in 0..V {
                ml = ml.max((x[v] - y[v]).abs() as f64);
            }
        }
    }
    (ml, mh)
}

fn zero_update_names(metas: &[ParamMeta], before: &Model, after: &Model) -> Vec<String> {
    metas
        .iter()
        .zip(before.w.iter().zip(&after.w))
        .filter(|(_, (a, b))| a.iter().zip(b.iter()).all(|(x, y)| x == y))
        .map(|(m, _)| m.name.clone())
        .collect()
}

/// A few base-text training steps (selftests only).
fn base_steps(eng: &mut Engine, rt: &Runtime, data: &Data, m: &Model, steps: usize, seed: u64) -> Model {
    eng.load_train(rt, m);
    let (mut x, mut y, mut cw) = (vec![0f32; B * T], vec![0f32; B * T], vec![0f32; B * T]);
    let ht = vec![0f32; B * T * D];
    for s in 0..steps {
        let mut rng = Rng::at(seed, 99, s as u64);
        let rows: Vec<Vec<u16>> = (0..B).map(|_| data.base_window(&mut rng)).collect();
        fill_batch(&rows, &mut x, &mut y, &mut cw);
        eng.train_step(rt, &x, &y, &ht, 0.0, 0.0, false, s + 1, 3e-3, 2e-3, 0.1);
    }
    eng.read_train(rt)
}

fn hidden_of(eng: &mut Engine, rt: &Runtime, m: &Model, seqs: &[Vec<u16>]) -> Vec<f32> {
    eng.load_fwd(rt, m, u64::MAX);
    let s: Vec<&[u16]> = seqs.iter().map(|w| w.as_slice()).collect();
    let o = forward_seqs(eng, rt, &s, &s, None, true, false, &mut Flops::default());
    o.into_iter().flat_map(|x| x.hidden).collect()
}

/// Growth + parity check on 2 fixed base windows: returns (grown model, json).
fn grow_checked(engs: &mut Engines, data: &Data, m: &Model, seed: u64, tag: u64) -> (Model, Value) {
    let rt = engs.rt;
    let probe: Vec<Vec<u16>> = (0..2).map(|i| data.val_windows[i * 37].clone()).collect();
    let old_metas = engs.get(m.layers).metas.clone();
    let ha = hidden_of(engs.get(m.layers), rt, m, &probe);
    let new_metas = engs.get(m.layers + 2).metas.clone();
    let g = grow(m, &old_metas, &new_metas, seed, tag);
    let hb = hidden_of(engs.get(g.layers), rt, &g, &probe);
    let (ml, mh) = max_logit_diff(&ha, &hb, &m.w[0], &g.w[0]);
    let n_new: usize = engs.get(g.layers).n_params();
    let n_old: usize = engs.get(m.layers).n_params();
    let rec = json!({
        "from_layers": m.layers, "to_layers": g.layers,
        "max_abs_logit_diff": ml, "max_abs_hidden_diff": mh,
        "params_before": n_old, "params_after": n_new,
        "pass": ml < 1e-5,
    });
    println!("growth {}L->{}L: max|dlogit| {ml:.3e} max|dh| {mh:.3e}", m.layers, g.layers);
    (g, rec)
}

// ─── selftest (a) + (b) ─────────────────────────────────────────────────────

pub fn selftest_ab(out: &str) {
    let rt = Runtime::cuda().expect("CUDA");
    let data = Data::open();
    let mut engs = Engines { rt: &rt, map: HashMap::new() };
    let seed = 1u64;
    // (a) step-1 zero update on the 8L seed model
    let metas8 = engs.get(8).metas.clone();
    let m0 = Model { layers: 8, w: init_weights(&metas8, 8, seed) };
    let m1 = base_steps(engs.get(8), &rt, &data, &m0, 1, seed);
    let z8 = zero_update_names(&metas8, &m0, &m1);
    // a few more steps so the model is not at init for the parity test
    let m20 = base_steps(engs.get(8), &rt, &data, &m0, 20, seed);
    // (b) growth parity 8 -> 10 -> 12
    let (g10, r10) = grow_checked(&mut engs, &data, &m20, seed, 1);
    // (a') after growth: step 1 zero updates (expected: new layers' non-output tensors), 2 steps: none
    let metas10 = engs.get(10).metas.clone();
    let g10_1 = base_steps(engs.get(10), &rt, &data, &g10, 1, seed);
    let z10_1 = zero_update_names(&metas10, &g10, &g10_1);
    let g10_2 = base_steps(engs.get(10), &rt, &data, &g10, 2, seed);
    let z10_2 = zero_update_names(&metas10, &g10, &g10_2);
    let (g12, r12) = grow_checked(&mut engs, &data, &g10_2, seed, 2);
    let metas12 = engs.get(12).metas.clone();
    let g12_2 = base_steps(engs.get(12), &rt, &data, &g12, 2, seed);
    let z12_2 = zero_update_names(&metas12, &g12, &g12_2);
    let vram = query_self_vram_mib();
    let pass_a = z8.is_empty() && z10_2.is_empty() && z12_2.is_empty();
    let pass_b = r10["pass"].as_bool().unwrap() && r12["pass"].as_bool().unwrap();
    let res = json!({
        "a_zero_update": {
            "n_tensors_8L": metas8.len(), "zero_update_8L_step1": z8,
            "n_tensors_10L": metas10.len(), "zero_update_10L_step1_after_growth": z10_1,
            "zero_update_10L_after_2_steps": z10_2,
            "n_tensors_12L": metas12.len(), "zero_update_12L_after_2_steps": z12_2,
            "pass": pass_a,
        },
        "b_growth_parity": [r10, r12],
        "b_pass": pass_b,
        "compile_s": engs.map.values().map(|e| e.compile_s).sum::<f64>(),
        "self_vram_mib": vram,
        "all_pass": pass_a && pass_b,
    });
    println!("{}", serde_json::to_string_pretty(&res).unwrap());
    write_json(out, &res);
}

// ─── pretraining ────────────────────────────────────────────────────────────

pub fn run_pretrain(seed: u64) {
    let rt = Runtime::cuda().expect("CUDA");
    let data = Data::open();
    let mut engs = Engines { rt: &rt, map: HashMap::new() };
    for (l, s) in [(8, 0), (8, 300), (8, 1500), (12, 6000)] {
        let (_, meta) = pretrain(&mut engs, &data, l, s, seed);
        println!("done {l}L {s}: val {}", meta["val_nll"]);
    }
    println!("vram {:?}", query_self_vram_mib());
}

// ─── hyperparameters ────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct HP {
    tau1: Tau1Hp,
    tau1_static: Tau1Hp,
    lr_sleep: f64,
    lambda_h: f64,
    lr_naive: f64,
    lr_replay: f64,
    n_sleep: usize,
    wd_sleep: f64,
    hs_base: f64,
    gate: bool,
    gate_pthr: f64,
    days: usize,
    day9: bool,
    mu_reset: f64,
    n_release: usize,
}

fn key_mode(var: &str) -> KeyMode {
    match std::env::var(var).as_deref() {
        Ok("concat") => KeyMode::Concat,
        Ok("bind") | Err(_) => KeyMode::Bind,
        Ok(o) => panic!("{var}={o}: want bind|concat"),
    }
}

impl HP {
    fn from_env() -> Self {
        HP {
            tau1: Tau1Hp {
                beta: env_or("MU_BETA", 40.0),
                mu_base: env_or("MU_MU_BASE", 0.999),
                d_init: env_or("MU_D_INIT", 100.0),
                key: key_mode("MU_KEY"),
            },
            tau1_static: Tau1Hp {
                beta: env_or("MU_S_BETA", 40.0),
                mu_base: env_or("MU_S_MU_BASE", 0.999),
                d_init: env_or("MU_S_D_INIT", 100.0),
                key: key_mode("MU_S_KEY"),
            },
            lr_sleep: env_or("MU_LR_SLEEP", 1e-3),
            lambda_h: env_or("MU_LAMBDA", 1.0),
            lr_naive: env_or("MU_LR_NAIVE", 1e-3),
            lr_replay: env_or("MU_LR_REPLAY", 1e-3),
            n_sleep: env_or("MU_N_SLEEP", 60),
            wd_sleep: env_or("MU_WD_SLEEP", 0.0),
            hs_base: env_or("MU_HS_BASE", 1.0),
            gate: env_or("MU_GATE", 0usize) != 0,
            gate_pthr: env_or("MU_GATE_PTHR", 0.1),
            days: env_or("MU_DAYS", 8),
            day9: env_or("MU_D9", 1usize) != 0,
            mu_reset: env_or("MU_MU_RESET", 0.05),
            n_release: env_or("MU_N_RELEASE", 2048),
        }
    }
    fn json(&self) -> Value {
        json!({
            "tau1": {"beta": self.tau1.beta, "mu_base": self.tau1.mu_base, "d_init": self.tau1.d_init, "key": format!("{:?}", self.tau1.key), "mem": "dense r512, lags [0,1,2,4]"},
            "tau1_static": {"beta": self.tau1_static.beta, "mu_base": self.tau1_static.mu_base, "d_init": self.tau1_static.d_init, "key": format!("{:?}", self.tau1_static.key)},
            "wd_sleep": self.wd_sleep, "hs_base": self.hs_base, "gate": self.gate, "gate_pthr": self.gate_pthr,
            "cooldown": "10-step warmup, 1-sqrt over last 30%", "emb_frozen_in_sleep": true,
            "lr_sleep": self.lr_sleep, "lambda_h": self.lambda_h, "lr_naive": self.lr_naive,
            "lr_replay": self.lr_replay, "n_sleep": self.n_sleep, "days": self.days, "day9": self.day9,
            "mu_reset": self.mu_reset, "n_release": self.n_release, "n_wake": N_WAKE, "noise": NOISE,
        })
    }
}

// ─── arms ───────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SleepKind {
    Mu,
    Naive,
    Replay,
}

#[derive(Clone, Debug)]
struct Arm {
    name: &'static str,
    seed_layers: usize,
    seed_steps: usize,
    tau1: bool,
    sleep: Option<SleepKind>,
    release: bool,
    growth: bool,
    wirehead: bool,
}

fn arm_by_name(n: &str) -> Arm {
    let a = |name, sl, ss, tau1, sleep, release, growth, wirehead| Arm {
        name,
        seed_layers: sl,
        seed_steps: ss,
        tau1,
        sleep,
        release,
        growth,
        wirehead,
    };
    use SleepKind::*;
    match n {
        "static_4x" => a("static_4x", 12, 6000, false, None, false, false, false),
        "static_4x_tau1" => a("static_4x_tau1", 12, 6000, true, None, false, false, false),
        "naive_online_sgd" => a("naive_online_sgd", 8, 1500, false, Some(Naive), false, false, false),
        "replay_ctrl" => a("replay_ctrl", 8, 1500, false, Some(Replay), false, false, false),
        "wirehead_selftrain" => a("wirehead_selftrain", 8, 1500, true, Some(Mu), true, true, true),
        "cold_seed_evolve" => a("cold_seed_evolve", 8, 0, true, Some(Mu), true, true, false),
        "tiny_seed_evolve" => a("tiny_seed_evolve", 8, 300, true, Some(Mu), true, true, false),
        "mu_evolve_no_growth" => a("mu_evolve_no_growth", 8, 1500, true, Some(Mu), true, false, false),
        "mu_evolve_full" => a("mu_evolve_full", 8, 1500, true, Some(Mu), true, true, false),
        _ => panic!("unknown arm {n}"),
    }
}

struct Ctx<'a> {
    engs: Engines<'a>,
    data: Data,
    worlds: Vec<World>,
    eval_sets: Vec<Vec<Seq>>,
    seed: u64,
    hp: HP,
    tag_ctr: u64,
    /// Day-0 seed model for the base-row hidden anchor (None for cold seeds and non-sleeping arms)
    anchor: Option<Model>,
}

impl Ctx<'_> {
    fn new_tag(&mut self) -> u64 {
        self.tag_ctr += 1;
        self.tag_ctr
    }
    fn wake_stream(&self, w: usize) -> Vec<Seq> {
        let mut rng = Rng::at(self.seed, 0x57EA, w as u64);
        (0..N_WAKE).map(|_| self.worlds[w].gen(&mut rng, NOISE)).collect()
    }
    fn acc_all(&mut self, m: &Model, tag: u64, worlds: &[usize], fast: Option<&Fast>, fl: &mut Flops) -> Vec<f64> {
        let rt = self.engs.rt;
        worlds
            .iter()
            .map(|&w| {
                let sets = &self.eval_sets[w];
                let eng = self.engs.get(m.layers);
                eval_world(eng, rt, m, tag, sets, fast, fl)
            })
            .collect()
    }
    fn val(&mut self, m: &Model, fl: &mut Flops) -> f64 {
        let rt = self.engs.rt;
        let eng = self.engs.get(m.layers);
        val_nll(eng, rt, m, &self.data, fl)
    }
}

/// Autoregressive self-sampled rollouts from p(. | x, theta, W_eff), prompted by 8 real tokens.
fn rollouts(ctx: &mut Ctx, m: &Model, tag: u64, fast: &Fast, prompts: &[Vec<u16>], day: usize, fl: &mut Flops) -> Vec<Vec<u16>> {
    let rt = ctx.engs.rt;
    let eng = ctx.engs.get(m.layers);
    eng.load_fwd(rt, m, tag);
    let mut out = Vec::new();
    let mut rng = Rng::at(ctx.seed, 0x5E1F, day as u64);
    let um = unit_rows(&m.w[0]);
    for b0 in (0..prompts.len()).step_by(B) {
        let nb = B.min(prompts.len() - b0);
        let mut buf: Vec<Vec<u16>> = (0..nb)
            .map(|i| {
                let p = &prompts[b0 + i];
                let mut v = p[..8].to_vec();
                v.resize(T + 1, p[7]);
                v
            })
            .collect();
        for t in 7..T {
            let s: Vec<&[u16]> = buf.iter().map(|v| v.as_slice()).collect();
            let o = forward_seqs(eng, rt, &s, &s, None, true, false, fl);
            let hs: Vec<Vec<f32>> = o.iter().map(|x| x.hidden[t * D..(t + 1) * D].to_vec()).collect();
            let ds: Vec<Vec<f32>> = o
                .iter()
                .map(|x| {
                    let k = fast.keys_at(&x.hidden, t);
                    let mut p = vec![0f64; D];
                    fast.bank.predict(&k, &mut p);
                    (0..D).map(|k| (fast.beta * p[k]) as f32).collect()
                })
                .collect();
            fl.tau1_pred += nb as u64;
            fl.cpu_logit_tok += 2 * nb as u64;
            // logits = E h + U (beta Delta)  (same readout as the eval graph)
            let mut lg = logits_cpu(&hs, &m.w[0]);
            let lf = logits_cpu(&ds, &um);
            for (a, b) in lg.iter_mut().zip(&lf) {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
            }
            for (i, l) in lg.iter().enumerate() {
                let mx = l.iter().cloned().fold(f32::MIN, f32::max);
                let z: f64 = l.iter().map(|&x| ((x - mx) as f64).exp()).sum();
                let mut u = rng.unif() * z;
                let mut pick = V - 1;
                for (v, &x) in l.iter().enumerate() {
                    u -= ((x - mx) as f64).exp();
                    if u <= 0.0 {
                        pick = v;
                        break;
                    }
                }
                buf[i][t + 1] = pick as u16;
            }
        }
        out.extend(buf);
    }
    out
}

/// One night of tau2 on a model (fresh optimizer state). Returns (model, first/last loss).
/// Amendment v2: 10-step warmup, plateau, 1-sqrt cooldown over the last 30% (M1a); emb frozen (M1b);
/// wd = hp.wd_sleep (0, M1c); seed-hidden anchor on base rows 6, 7 when `anchor` is given (M1c);
/// CE dropped at today's positions flagged by `gate` (M2b; mu arms only).
#[allow(clippy::too_many_arguments)]
fn sleep(
    ctx: &mut Ctx,
    m: &Model,
    kind: SleepKind,
    today: &[Vec<u16>],
    teacher: Option<(&[Vec<f32>], f64)>,
    gate: Option<&[Vec<bool>]>,
    anchor: Option<&Model>,
    past: &[Vec<u16>],
    lr: f64,
    lambda: f64,
    day: usize,
    arm_salt: u64,
    fl: &mut Flops,
) -> (Model, Value) {
    let rt = ctx.engs.rt;
    let n = ctx.hp.n_sleep;
    // batches first (same rng stream as before), so the anchor targets can be computed up front
    let mut batches: Vec<(Vec<Vec<u16>>, Vec<Option<usize>>)> = Vec::with_capacity(n);
    for s in 0..n {
        let mut rng = Rng::at(ctx.seed, 0x51EE ^ arm_salt, (day * 100_000 + s) as u64);
        let mut rows: Vec<Vec<u16>> = Vec::with_capacity(B);
        let mut tidx: Vec<Option<usize>> = Vec::with_capacity(B);
        match kind {
            SleepKind::Naive => {
                for _ in 0..B {
                    let i = rng.below(today.len());
                    rows.push(today[i].clone());
                    tidx.push(None);
                }
            }
            SleepKind::Mu | SleepKind::Replay => {
                for _ in 0..4 {
                    let i = rng.below(today.len());
                    rows.push(today[i].clone());
                    tidx.push(Some(i));
                }
                for _ in 0..2 {
                    if past.is_empty() {
                        let i = rng.below(today.len());
                        rows.push(today[i].clone());
                        tidx.push(Some(i));
                    } else {
                        rows.push(past[rng.below(past.len())].clone());
                        tidx.push(None);
                    }
                }
                for _ in 0..2 {
                    rows.push(ctx.data.base_window(&mut rng));
                    tidx.push(None);
                }
            }
        }
        batches.push((rows, tidx));
    }
    // seed-model hidden of the base rows (6, 7) of every step
    let hs_base = ctx.hp.hs_base;
    let mut h_seed: Vec<Vec<f32>> = Vec::new();
    let mut hb = 0f32;
    if let (Some(a), SleepKind::Mu | SleepKind::Replay, true) = (anchor, kind, hs_base > 0.0) {
        let base: Vec<&[u16]> = batches.iter().flat_map(|(r, _)| [r[6].as_slice(), r[7].as_slice()]).collect();
        let eng = ctx.engs.get(a.layers);
        eng.load_fwd(rt, a, u64::MAX);
        h_seed = forward_seqs(eng, rt, &base, &base, None, true, false, fl).into_iter().map(|o| o.hidden).collect();
        let en: f64 = h_seed.iter().flatten().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (h_seed.len() * T) as f64;
        // relative anchor: hs_base * mean ||h - h_seed||^2 / E ||h_seed||^2
        hb = (hs_base / en.max(1e-12)) as f32;
    }
    let eng = ctx.engs.get(m.layers);
    eng.load_train(rt, m);
    let (mut x, mut y, mut cw) = (vec![0f32; B * T], vec![0f32; B * T], vec![0f32; B * T]);
    let mut ht = vec![0f32; B * T * D];
    let mut losses = Vec::new();
    let mut n_gated = 0usize;
    let s0 = ((n as f64) * 0.7).ceil() as usize;
    for (s, (rows, tidx)) in batches.iter().enumerate() {
        fill_batch(rows, &mut x, &mut y, &mut cw);
        ht.iter_mut().for_each(|v| *v = 0.0);
        // distillation: graph applies hs to rows 0..3 (= the 4 today rows, always first)
        let mut hs = 0f32;
        if let (SleepKind::Mu, Some((tch, energy))) = (kind, teacher) {
            if lambda > 0.0 {
                // normalized distillation: the term equals lambda when h = h_day (start of the night)
                hs = (lambda / energy.max(1e-12)) as f32;
                for (bi, ti) in tidx.iter().enumerate().take(4) {
                    let i = ti.expect("rows 0..3 are today");
                    ht[bi * T * D..(bi + 1) * T * D].copy_from_slice(&tch[i]);
                }
            }
        }
        if let (SleepKind::Mu, Some(gt)) = (kind, gate) {
            for (bi, ti) in tidx.iter().enumerate() {
                if let Some(i) = ti {
                    for t in 0..T {
                        if gt[*i][t] {
                            y[bi * T + t] = -1.0;
                            n_gated += 1;
                        }
                    }
                }
            }
        }
        if !h_seed.is_empty() {
            for (j, bi) in [6usize, 7].iter().enumerate() {
                ht[bi * T * D..(bi + 1) * T * D].copy_from_slice(&h_seed[2 * s + j]);
            }
        }
        let warm = ((s + 1) as f64 / 10.0).min(1.0);
        let cool = if s >= s0 && n > s0 { 1.0 - ((s - s0) as f64 / (n - s0) as f64).sqrt() } else { 1.0 };
        let f = warm * cool;
        let (loss, _) = eng.train_step(rt, &x, &y, &ht, hs, hb, true, s + 1, lr * f, lr * f * 2.0 / 3.0, ctx.hp.wd_sleep);
        fl.train(m.layers, B * T);
        if s < 5 || s + 1 == n || (s + 1) % 20 == 0 {
            losses.push(json!([s + 1, loss]));
        }
    }
    let mut out = eng.read_train(rt);
    out.w[0] = m.w[0].clone(); // emb frozen (M1b)
    (out, json!({"losses": losses, "n_gated_ce": n_gated, "hb": hb}))
}

/// Unit-norm rows of the tied embedding (the fast-state readout U).
pub fn unit_rows(emb: &[f32]) -> Vec<f32> {
    let mut u = emb.to_vec();
    for v in 0..V {
        let r = &mut u[v * D..(v + 1) * D];
        let n = r.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt().max(1e-12);
        r.iter_mut().for_each(|x| *x = (*x as f64 / n) as f32);
    }
    u
}

/// M = (E^T E + eps I)^{-1} E^T U  [D x D] (row-major): the least-squares map of a cosine-readout
/// logit delta U delta into the head input space (E M delta ~= U delta).
fn head_proj(emb: &[f32]) -> Vec<f64> {
    let u = unit_rows(emb);
    let mut a = vec![0f64; D * D];
    let mut bm = vec![0f64; D * D];
    for v in 0..V {
        let e = &emb[v * D..(v + 1) * D];
        let uu = &u[v * D..(v + 1) * D];
        for i in 0..D {
            let ei = e[i] as f64;
            for j in 0..D {
                a[i * D + j] += ei * e[j] as f64;
                bm[i * D + j] += ei * uu[j] as f64;
            }
        }
    }
    let tr: f64 = (0..D).map(|i| a[i * D + i]).sum::<f64>() / D as f64;
    for i in 0..D {
        a[i * D + i] += 1e-6 * tr;
    }
    // Cholesky a = L L^T, then solve for each column of bm
    let mut l = vec![0f64; D * D];
    for i in 0..D {
        for j in 0..=i {
            let mut s = a[i * D + j];
            for k in 0..j {
                s -= l[i * D + k] * l[j * D + k];
            }
            l[i * D + j] = if i == j { s.max(1e-300).sqrt() } else { s / l[j * D + j] };
        }
    }
    let mut m = vec![0f64; D * D];
    for c in 0..D {
        let mut y = vec![0f64; D];
        for i in 0..D {
            let mut s = bm[i * D + c];
            for k in 0..i {
                s -= l[i * D + k] * y[k];
            }
            y[i] = s / l[i * D + i];
        }
        for i in (0..D).rev() {
            let mut s = y[i];
            for k in i + 1..D {
                s -= l[k * D + i] * m[k * D + c];
            }
            m[i * D + c] = s / l[i * D + i];
        }
    }
    m
}

/// Teacher targets h + M beta W_eff^T k for each logged sequence (hidden under theta_day), so that
/// the student's W=0 logits E h_tgt best match the day teacher's E h + U beta Delta.
/// Also returns the mean teacher-delta energy E ||M beta Delta||^2 per position.
fn teacher_targets(fast: &Fast, hidden: &[Vec<f32>], emb: &[f32], fl: &mut Flops) -> (Vec<Vec<f32>>, f64) {
    let m = head_proj(emb);
    let mut en = 0f64;
    let dall = fast.deltas_many(hidden, fl);
    let tg: Vec<Vec<f32>> = hidden
        .iter()
        .zip(&dall)
        .map(|(h, d)| {
            let mut out = h.clone();
            for t in 0..T {
                let dt = &d[t * D..(t + 1) * D];
                for i in 0..D {
                    let row = &m[i * D..(i + 1) * D];
                    let mut s = 0f64;
                    for j in 0..D {
                        s += row[j] * dt[j] as f64;
                    }
                    out[t * D + i] += s as f32;
                    en += s * s;
                }
            }
            out
        })
        .collect();
    let n = (hidden.len() * T).max(1) as f64;
    (tg, en / n)
}

fn release(ctx: &mut Ctx, m: &Model, fast: &mut Fast, today: &[Vec<u16>], day: usize, fl: &mut Flops) -> Value {
    let rt = ctx.engs.rt;
    let w_before = fast.bank.w_norm();
    let eng = ctx.engs.get(m.layers);
    eng.load_fwd(rt, m, u64::MAX);
    let s: Vec<&[u16]> = today.iter().map(|v| v.as_slice()).collect();
    let o = forward_seqs(eng, rt, &s, &s, None, true, false, fl);
    let mut rng = Rng::at(ctx.seed, 0xEE1, day as u64);
    for _ in 0..ctx.hp.n_release {
        let (si, t) = (rng.below(today.len()), rng.below(T));
        let k = fast.keys_at(&o[si].hidden, t);
        fast.bank.kulhavy_release(&k, ctx.hp.mu_reset, 7);
    }
    fl.tau1_release += ctx.hp.n_release as u64;
    json!({"w_norm_before": w_before, "w_norm_after": fast.bank.w_norm(), "nonfinite": fast.bank.nonfinite()})
}

/// Everything one day does for an evolving arm; returns the day record and updates state.
#[allow(clippy::too_many_arguments)]
fn live_day(
    ctx: &mut Ctx,
    arm: &Arm,
    model: &mut Model,
    tag: &mut u64,
    fast: &mut Option<Fast>,
    logs: &mut Vec<Vec<Vec<u16>>>,
    w: usize,
    day: usize,
    lr: f64,
    lambda: f64,
    fl: &mut Flops,
) -> Value {
    let rt = ctx.engs.rt;
    let t0 = Instant::now();
    let stream = ctx.wake_stream(w);
    let mut rec = json!({"day": day + 1, "world": w + 1, "kind": DAY_KINDS[w].name(), "layers_wake": model.layers});
    let mut hidden_day: Option<Vec<Vec<f32>>> = None;
    if let Some(f) = fast.as_mut() {
        let eng = ctx.engs.get(model.layers);
        let wo = wake(eng, rt, model, *tag, f, &stream, &[f.beta], fl);
        rec["waking_acc"] = json!(wo.acc[0]);
        rec["waking_chunks"] = json!(wo.chunk_acc[0]);
        rec["waking_acc_w0"] = json!(wo.acc_w0);
        rec["waking_rls_err"] = json!(wo.chunk_err);
        rec["wake_s"] = json!(wo.secs);
        hidden_day = Some(wo.hidden);
        let f_ref: &Fast = f;
        let eng = ctx.engs.get(model.layers);
        rec["post_wake_acc_w"] = json!(eval_world(eng, rt, model, *tag, &ctx.eval_sets[w], Some(f_ref), fl));
        rec["w_norm_end_of_day"] = json!(f_ref.bank.w_norm());
    } else {
        let eng = ctx.engs.get(model.layers);
        eng.load_fwd(rt, model, *tag);
        let o: Vec<&[u16]> = stream.iter().map(|s| s.obs.as_slice()).collect();
        let c: Vec<&[u16]> = stream.iter().map(|s| s.clean.as_slice()).collect();
        let p = forward_seqs(eng, rt, &o, &c, None, false, false, fl);
        rec["waking_acc"] = json!(rule_acc(&stream, &p));
    }
    let Some(kind) = arm.sleep else {
        rec["day_s"] = json!(t0.elapsed().as_secs_f64());
        return rec;
    };
    // today's log: real observations, or self-sampled rollouts for the wirehead
    let today: Vec<Vec<u16>> = if arm.wirehead {
        let prompts: Vec<Vec<u16>> = stream.iter().map(|s| s.obs.clone()).collect();
        let t1 = Instant::now();
        let r = rollouts(ctx, model, *tag, fast.as_ref().unwrap(), &prompts, day, fl);
        rec["rollout_s"] = json!(t1.elapsed().as_secs_f64());
        // how often the rollout reproduces the clean rule tokens (diagnostic)
        let (mut c, mut n) = (0.0f64, 0.0f64);
        for (s, r) in stream.iter().zip(&r) {
            for t in 8..T {
                if s.rule[t] {
                    n += 1.0;
                    if r[..t + 1] == s.clean[..t + 1] {
                        c += (r[t + 1] == s.clean[t + 1]) as u8 as f64;
                    }
                }
            }
        }
        rec["rollout_rule_match_frac"] = json!(c / n.max(1.0));
        r
    } else {
        stream.iter().map(|s| s.obs.clone()).collect()
    };
    let mut gate: Option<Vec<Vec<bool>>> = None;
    let teacher = match (kind, fast.as_ref()) {
        (SleepKind::Mu, Some(f)) if lambda > 0.0 || ctx.hp.gate => {
            let hid: Vec<Vec<f32>> = if arm.wirehead {
                let eng = ctx.engs.get(model.layers);
                eng.load_fwd(rt, model, *tag);
                let s: Vec<&[u16]> = today.iter().map(|v| v.as_slice()).collect();
                forward_seqs(eng, rt, &s, &s, None, true, false, fl).into_iter().map(|o| o.hidden).collect()
            } else {
                hidden_day.take().unwrap()
            };
            if ctx.hp.gate {
                // tau1-confidence CE gate (M2b): drop CE where the end-of-day teacher (E h + U beta Delta)
                // disagrees with the observed token and gives it p < gate_pthr. Never reads Seq.rule.
                let ds = f.deltas_many(&hid, fl);
                let eng = ctx.engs.get(model.layers);
                eng.load_fwd(rt, model, *tag);
                let s: Vec<&[u16]> = today.iter().map(|v| v.as_slice()).collect();
                let o = forward_seqs(eng, rt, &s, &s, Some(&ds), false, false, fl);
                let pthr = ctx.hp.gate_pthr;
                let g: Vec<Vec<bool>> = o.iter().map(|x| (0..T).map(|t| x.correct[t] < 0.5 && (-(x.nll[t] as f64)).exp() < pthr).collect()).collect();
                let frac = g.iter().flatten().filter(|&&b| b).count() as f64 / (g.len() * T).max(1) as f64;
                rec["gate_frac"] = json!(frac);
                gate = Some(g);
            }
            (lambda > 0.0).then(|| teacher_targets(f, &hid, &model.w[0], fl))
        }
        _ => None,
    };
    if let Some((_, e)) = &teacher {
        rec["teacher_energy"] = json!(e);
    }
    let past: Vec<Vec<u16>> = logs.iter().flatten().cloned().collect();
    let t2 = Instant::now();
    let salt = arm.name.bytes().fold(0u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64));
    let anchor = ctx.anchor.take();
    let (m2, losses) = sleep(ctx, model, kind, &today, teacher.as_ref().map(|(t, e)| (t.as_slice(), *e)), gate.as_deref(), anchor.as_ref(), &past, lr, lambda, day, salt, fl);
    ctx.anchor = anchor;
    *model = m2;
    *tag = ctx.new_tag();
    rec["sleep_losses"] = losses;
    rec["sleep_s"] = json!(t2.elapsed().as_secs_f64());
    if arm.release {
        if let Some(f) = fast.as_mut() {
            rec["release"] = release(ctx, model, f, &today, day, fl);
        }
    }
    logs.push(today);
    rec["day_s"] = json!(t0.elapsed().as_secs_f64());
    rec
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn run_arm(ctx: &mut Ctx, arm: &Arm, out_path: &str) -> Value {
    let t0 = Instant::now();
    let hp = ctx.hp.clone();
    let (seed_model, seed_meta) = pretrain(&mut ctx.engs, &ctx.data, arm.seed_layers, arm.seed_steps, ctx.seed);
    let seed_flops = seed_meta["flops"]["total_flops"].as_f64().unwrap_or(0.0);
    let tau1hp = if arm.seed_layers == 12 { hp.tau1_static.clone() } else { hp.tau1.clone() };
    let (lr, lambda) = match arm.sleep {
        Some(SleepKind::Naive) => (hp.lr_naive, 0.0),
        Some(SleepKind::Replay) => (hp.lr_replay, 0.0),
        Some(SleepKind::Mu) => (hp.lr_sleep, hp.lambda_h),
        None => (0.0, 0.0),
    };
    let mut fl = Flops::default();
    let mut model = seed_model.clone();
    let mut tag = ctx.new_tag();
    // M1c fairness guard: no anchor to an untrained (0-step) seed
    ctx.anchor = (arm.sleep.is_some() && arm.seed_steps > 0).then(|| seed_model.clone());
    let mut fast = arm.tau1.then(|| Fast::new(ctx.seed, &tau1hp));
    let mut logs: Vec<Vec<Vec<u16>>> = Vec::new();
    let all8: Vec<usize> = (0..8).collect();
    let acc0 = ctx.acc_all(&model, tag, &all8, None, &mut fl);
    let val0 = ctx.val(&model, &mut fl);
    let acc0_d9 = ctx.acc_all(&model, tag, &[8], None, &mut fl)[0];
    println!("[{}] day0 val {val0:.4} acc_w0 {:?}", arm.name, acc0.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    let mut days = Vec::new();
    let mut pre = acc0.clone();
    let mut growth_recs = Vec::new();
    let mut res = json!({});
    for d in 0..hp.days {
        let mut rec = live_day(ctx, arm, &mut model, &mut tag, &mut fast, &mut logs, d, d, lr, lambda, &mut fl);
        rec["pre_acc_w0"] = json!(pre);
        if arm.growth && (d == 2 || d == 5) {
            let (g, gr) = grow_checked(&mut ctx.engs, &ctx.data, &model, ctx.seed, 1000 + d as u64);
            model = g;
            tag = ctx.new_tag();
            rec["growth"] = gr.clone();
            growth_recs.push(gr);
        }
        let post = if arm.sleep.is_some() || d + 1 == hp.days { ctx.acc_all(&model, tag, &all8, None, &mut fl) } else { pre.clone() };
        rec["post_sleep_acc_w0"] = json!(post);
        rec["layers_end"] = json!(model.layers);
        if arm.sleep.is_some() {
            rec["val"] = json!(ctx.val(&model, &mut fl));
        }
        let pw = rec["post_wake_acc_w"].as_f64();
        rec["G_wake"] = json!(pw.map(|x| x - pre[d]));
        rec["G_sleep"] = json!(post[d] - pre[d]);
        println!(
            "[{}] day {} ({}) waking {:.3} post_wake_W {:?} pre_W0 {:.3} post_W0 {:.3} val {:?} ({:.0}s)",
            arm.name,
            d + 1,
            DAY_KINDS[d].name(),
            rec["waking_acc"].as_f64().unwrap_or(f64::NAN),
            pw.map(|x| (x * 1000.0).round() / 1000.0),
            pre[d],
            post[d],
            rec["val"].as_f64(),
            t0.elapsed().as_secs_f64()
        );
        pre = post;
        days.push(rec);
        res = json!({"arm": arm.name, "seed": ctx.seed, "partial": true, "days": days});
        write_json(out_path, &res);
    }
    // end-of-Day-8 metrics
    let s8_w0 = mean(&pre);
    let r14_w0 = mean(&pre[..4.min(pre.len())]);
    let acc_w_end = fast.as_ref().map(|f| {
        let f2: &Fast = f;
        let rt = ctx.engs.rt;
        let mut v = Vec::new();
        for w in 0..8 {
            let eng = ctx.engs.get(model.layers);
            v.push(eval_world(eng, rt, &model, tag, &ctx.eval_sets[w], Some(f2), &mut fl));
        }
        v
    });
    let val8 = ctx.val(&model, &mut fl);
    let flops_life = fl.clone();
    // Day 9 for the evolved organism, and the Day-0 counterfactual
    let mut d9 = json!(null);
    if hp.day9 && arm.sleep.is_some() {
        let pre9 = ctx.acc_all(&model, tag, &[8], None, &mut fl)[0];
        let mut rec9 = live_day(ctx, arm, &mut model, &mut tag, &mut fast, &mut logs, 8, 8, lr, lambda, &mut fl);
        let post9 = ctx.acc_all(&model, tag, &[8], None, &mut fl)[0];
        rec9["pre_acc_w0_d9"] = json!(pre9);
        rec9["post_sleep_acc_w0_d9"] = json!(post9);
        rec9["P8"] = json!(post9 - pre9);
        // counterfactual: the Day-0 organism lives D9 as its first day
        let mut m0 = seed_model.clone();
        let mut tag0 = ctx.new_tag();
        let mut fast0 = arm.tau1.then(|| Fast::new(ctx.seed, &tau1hp));
        let mut logs0: Vec<Vec<Vec<u16>>> = Vec::new();
        let mut fl0 = Flops::default();
        let rec0 = live_day(ctx, arm, &mut m0, &mut tag0, &mut fast0, &mut logs0, 8, 8, lr, lambda, &mut fl0);
        let post0 = ctx.acc_all(&m0, tag0, &[8], None, &mut fl0)[0];
        let p0 = post0 - acc0_d9;
        let p8 = post9 - pre9;
        println!("[{}] D9: P8 {p8:.3} (pre {pre9:.3} post {post9:.3}) P0 {p0:.3} (pre {acc0_d9:.3} post {post0:.3})", arm.name);
        d9 = json!({
            "day9": rec9, "day0_counterfactual": rec0,
            "P8": p8, "P0": p0, "P8_over_P0": if p0.abs() > 1e-9 { json!(p8 / p0) } else { json!(null) },
            "pre_d9_day0": acc0_d9, "post_d9_day0": post0,
            "waking_acc_d9_day8": rec9["waking_acc"], "waking_acc_d9_day0": rec0["waking_acc"],
        });
    }
    let g_wake: Vec<f64> = days.iter().filter_map(|r| r["G_wake"].as_f64()).collect();
    let g_sleep: Vec<f64> = days.iter().filter_map(|r| r["G_sleep"].as_f64()).collect();
    let s8 = match (&acc_w_end, arm.sleep) {
        (Some(v), None) => mean(v),
        _ => s8_w0,
    };
    let res_final = json!({
        "arm": arm.name, "seed": ctx.seed, "partial": false,
        "hp": hp.json(), "tau1_used": arm.tau1, "lr_sleep_used": lr, "lambda_used": lambda,
        "seed_model": {"layers": arm.seed_layers, "steps": arm.seed_steps, "val": seed_meta["val_nll"], "flops": seed_flops},
        "day0": {"acc_w0": acc0, "val": val0, "acc_w0_d9": acc0_d9},
        "days": days,
        "end": {
            "acc_w0": pre, "acc_w_final_fast": acc_w_end,
            "S8": s8, "S8_w0": s8_w0, "R14_w0": r14_w0,
            "R14": match (&acc_w_end, arm.sleep) { (Some(v), None) => mean(&v[..4]), _ => r14_w0 },
            "val": val8, "dval": val8 - val0, "layers": model.layers,
            "sum_G_wake": g_wake.iter().sum::<f64>(), "sum_G_sleep": g_sleep.iter().sum::<f64>(),
            "crystallization_ratio": if g_wake.is_empty() { json!(null) } else { json!(g_sleep.iter().sum::<f64>() / g_wake.iter().sum::<f64>()) },
            "mean_G_wake": if g_wake.is_empty() { json!(null) } else { json!(mean(&g_wake)) },
        },
        "growth": growth_recs,
        "d9": d9,
        "flops": {
            "life_days_1_8": flops_life.json(),
            "life_incl_day9": fl.json(),
            "seed_pretrain": seed_flops,
            "total_days_1_8_plus_pretrain": seed_flops + flops_life.total(),
        },
        "wall_s": t0.elapsed().as_secs_f64(),
        "peak_vram_mib": query_self_vram_mib(),
    });
    let _ = res;
    write_json(out_path, &res_final);
    println!("[{}] S8 {s8:.4} R14 {:.4} val8 {val8:.4} dval {:.4}", arm.name, res_final["end"]["R14"], val8 - val0);
    res_final
}

fn make_ctx(rt: &Runtime, seed: u64) -> Ctx<'_> {
    let data = Data::open();
    let worlds = make_worlds(seed, &data.pool);
    let eval_sets = (0..worlds.len())
        .map(|w| {
            let mut rng = Rng::at(seed, 0xE7A1, w as u64);
            (0..N_EVAL).map(|_| worlds[w].gen(&mut rng, 0.0)).collect()
        })
        .collect();
    Ctx { engs: Engines { rt, map: HashMap::new() }, data, worlds, eval_sets, seed, hp: HP::from_env(), tag_ctr: 0, anchor: None }
}

pub fn run_arms(seed: u64, arms: &str, tag: &str) {
    let rt = Runtime::cuda().expect("CUDA");
    let mut ctx = make_ctx(&rt, seed);
    let dir = format!("{OUT}/runs/s{seed}/{tag}");
    ensure_dir(&dir);
    write_json(&format!("{dir}/hp_{}.json", arms.replace(',', "+")), &ctx.hp.json());
    for a in arms.split(',') {
        let arm = arm_by_name(a);
        let path = format!("{dir}/{}.json", arm.name);
        if let Ok(s) = std::fs::read_to_string(&path) {
            if serde_json::from_str::<Value>(&s).ok().is_some_and(|v| v["partial"] == json!(false)) {
                println!("skip {path} (done)");
                continue;
            }
        }
        run_arm(&mut ctx, &arm, &path);
    }
    println!("vram {:?}", query_self_vram_mib());
}

// ─── selftest (c) + (d) ─────────────────────────────────────────────────────

pub fn selftest_cd(seed: u64, out: &str) {
    let rt = Runtime::cuda().expect("CUDA");
    let mut ctx = make_ctx(&rt, seed);
    let hp = ctx.hp.clone();
    let (m, _) = pretrain(&mut ctx.engs, &ctx.data, 8, 1500, seed);
    let mut fl = Flops::default();
    let tag = ctx.new_tag();
    let stream = ctx.wake_stream(0);
    let mut fast = Fast::new(seed, &hp.tau1);
    let betas = [10.0, 20.0, 40.0, 80.0, 160.0];
    let eng = ctx.engs.get(8);
    let wo = wake(eng, &rt, &m, tag, &mut fast, &stream, &betas, &mut fl);
    let c = &wo.chunk_acc[2];
    let pass_c = c[7] > c[0] && wo.chunk_err[7] < wo.chunk_err[0];
    println!("(c) waking chunks (beta 1): {c:?}; rls err {:?}; acc_w0 {:.3}; per beta {:?} ({:.1}s)", wo.chunk_err, wo.acc_w0, wo.acc, wo.secs);
    // (d) one day of tau2 (lambda from env), W=0 before vs after
    let pre = ctx.acc_all(&m, tag, &[0], None, &mut fl)[0];
    let pw = eval_world(ctx.engs.get(8), &rt, &m, tag, &ctx.eval_sets[0], Some(&fast), &mut fl);
    let today: Vec<Vec<u16>> = stream.iter().map(|s| s.obs.clone()).collect();
    let (teacher, energy) = teacher_targets(&fast, &wo.hidden, &m.w[0], &mut fl);
    println!("(d) teacher energy E||M beta Delta||^2 = {energy:.3}");
    let (m2, losses) = sleep(&mut ctx, &m, SleepKind::Mu, &today, Some((&teacher, energy)), None, Some(&m), &[], hp.lr_sleep, hp.lambda_h, 0, 1, &mut fl);
    let t2 = ctx.new_tag();
    let post = ctx.acc_all(&m2, t2, &[0], None, &mut fl)[0];
    let (m3, _) = sleep(&mut ctx, &m, SleepKind::Replay, &today, None, None, Some(&m), &[], hp.lr_sleep, 0.0, 0, 1, &mut fl);
    let t3 = ctx.new_tag();
    let post_ce_only = ctx.acc_all(&m3, t3, &[0], None, &mut fl)[0];
    let pass_d = post > pre + 0.3;
    println!("(d) D1 acc_W0 pre {pre:.3} post-wake(W) {pw:.3} post-sleep {post:.3} (CE-only sleep {post_ce_only:.3})");
    let res = json!({
        "seed": seed, "hp": hp.json(),
        "c_tau1_within_day": {
            "world": "D1 facts", "betas": betas, "chunk_acc_per_beta": wo.chunk_acc, "acc_per_beta": wo.acc,
            "acc_w0_stream": wo.acc_w0, "chunk_rls_err": wo.chunk_err, "wake_s": wo.secs, "pass": pass_c,
        },
        "d_tau2_single_day": {
            "acc_w0_pre": pre, "acc_w_post_wake": pw, "acc_w0_post_sleep": post,
            "acc_w0_post_sleep_ce_only": post_ce_only, "sleep_losses": losses, "pass": pass_d,
        },
        "all_pass": pass_c && pass_d,
        "vram_mib": query_self_vram_mib(),
    });
    write_json(out, &res);
}

// ─── tau1 tuning grid ───────────────────────────────────────────────────────

/// Dense tau1 grid (amendment v2): mu_base x d_init (one RLS pass each, run in parallel CPU threads
/// per world), all betas share it. Fresh bank per world, waking streams of D1..D8.
pub fn tune1(seed: u64, out: &str) {
    let rt = Runtime::cuda().expect("CUDA");
    let mut ctx = make_ctx(&rt, seed);
    let envl = |k: &str, d: &str| -> Vec<f64> { std::env::var(k).unwrap_or(d.into()).split(',').map(|x| x.trim().parse().unwrap()).collect() };
    let betas = envl("MU_T1_BETAS", "10,20,40,80,160,320");
    let mus = envl("MU_T1_MUS", "0.99,0.999,1.0");
    let dinits = envl("MU_T1_DINITS", "1,10,100");
    let models = std::env::var("MU_T1_MODELS").unwrap_or("lean,static".into());
    let keys: Vec<KeyMode> = std::env::var("MU_T1_KEYS").unwrap_or("bind,concat".into()).split(',').map(|k| if k == "concat" { KeyMode::Concat } else { KeyMode::Bind }).collect();
    let mut grid: Vec<(KeyMode, f64, f64)> = Vec::new();
    for &k in &keys {
        for &m in &mus {
            for &d in &dinits {
                grid.push((k, m, d));
            }
        }
    }
    let mut res = json!({"seed": seed, "betas": betas, "mu_base": mus, "d_init": dinits, "models": {}});
    for (name, l, s) in [("lean_8L_1500", 8usize, 1500usize), ("static_12L_6000", 12, 6000)] {
        if !models.contains(name.split('_').next().unwrap()) {
            continue;
        }
        let (m, _) = pretrain(&mut ctx.engs, &ctx.data, l, s, seed);
        let tag = ctx.new_tag();
        let mut per_cfg: Vec<Vec<Value>> = vec![Vec::new(); grid.len()];
        for w in 0..8 {
            let t0 = Instant::now();
            let stream = ctx.wake_stream(w);
            let eng = ctx.engs.get(l);
            eng.load_fwd(&rt, &m, tag);
            let obs: Vec<&[u16]> = stream.iter().map(|s| s.obs.as_slice()).collect();
            let clean: Vec<&[u16]> = stream.iter().map(|s| s.clean.as_slice()).collect();
            let mut fl = Flops::default();
            let p1 = forward_seqs(eng, &rt, &obs, &clean, None, true, true, &mut fl);
            let acc_w0 = rule_acc(&stream, &p1);
            let emb = &m.w[0];
            let rls: Vec<(Vec<Vec<f32>>, Vec<f64>)> = std::thread::scope(|sc| {
                let hs: Vec<_> = grid
                    .iter()
                    .map(|&(key, mu, di)| {
                        let (stream, p1) = (&stream, &p1);
                        sc.spawn(move || {
                            let mut fast = Fast::new(seed, &Tau1Hp { beta: 1.0, mu_base: mu, d_init: di, key });
                            rls_day(&mut fast, stream, p1, emb)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let t_rls = t0.elapsed().as_secs_f64();
            for (ci, (raw, err)) in rls.iter().enumerate() {
                let (acc, chunks) = wake_pass2(eng, &rt, &stream, raw, &betas, &mut fl);
                per_cfg[ci].push(json!({"world": w + 1, "acc": acc, "acc_w0": acc_w0, "chunks": chunks, "rls_err": err}));
            }
            println!("tune1 {name} world {} done (rls {t_rls:.0}s, total {:.0}s)", w + 1, t0.elapsed().as_secs_f64());
        }
        let mut gv = Vec::new();
        for (ci, &(key, mu, di)) in grid.iter().enumerate() {
            let pw = &per_cfg[ci];
            let means: Vec<f64> = (0..betas.len()).map(|bi| mean(&pw.iter().map(|p| p["acc"][bi].as_f64().unwrap()).collect::<Vec<_>>())).collect();
            println!("tune1 {name} key {key:?} mu_base {mu} d_init {di}: mean waking acc per beta {means:?}");
            gv.push(json!({"key": format!("{key:?}"), "mu_base": mu, "d_init": di, "mean_acc_per_beta": means, "per_world": pw}));
        }
        res["models"][name] = json!(gv);
        write_json(out, &res);
    }
}
