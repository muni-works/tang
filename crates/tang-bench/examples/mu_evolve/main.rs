//! mu-evolve: pre-registered test of neural self-evolution (tau1 fast state, tau2 consolidation +
//! Kulhavy release, tau3 zero-init growth) over 8 sequential novel worlds. See
//! /tmp/opencode/threads3/mu_evolve/PREREG.md.
//!
//! Subcommands:
//!   selftest_ab [out.json]          zero-update + growth parity (random init, no data needed)
//!   pretrain <seed>                 8L cold/300/1500 + 12L 6000 seed models (skips existing)
//!   selftest_cd <seed> [out.json]   tau1 within-day improvement + single-day tau2 transfer
//!   tune1 <seed> [out.json]         tau1 grid on the Day-0 seeds (lean 8L and static 12L)
//!   arms <seed> <arm,arm,..> <tag>  run arms (hyperparameters from env, see HP::from_env)

use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use serde_json::{json, Value};
use tang_bench::ir_model::compile_with_barriers;
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};

#[allow(dead_code)]
mod ir;
mod dense;
mod worlds;
use ir::{input_index, lm_forward, lm_micro_grad, lm_opt_step, BackboneCfg, OptKind, OrthKind, ParamMeta, EOT};
use dense::{DenseBank, DenseCfg, KeyMode, LagKey};
/// dense fast-state key dimension (amendment v2)
const KEY_R: usize = 512;
use worlds::{make_worlds, Rng, Seq, World, DAY_KINDS};

const DATA: &str = "/mnt/data/scratch/text/lm/tok32k_v2/shards_smoke80";
const OUT: &str = "/tmp/opencode/threads3/mu_evolve";
const B: usize = 8;
const T: usize = 256;
const D: usize = 256;
const V: usize = 32000;
const FF: usize = 480;
const N_WAKE: usize = 64;
const N_EVAL: usize = 16;
const N_VAL: usize = 128;
const NOISE: f64 = 0.15;

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn write_atomic(path: &str, bytes: &[u8]) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = format!("{path}.tmp");
    let mut f = std::fs::File::create(&tmp).unwrap();
    f.write_all(bytes).unwrap();
    f.sync_all().unwrap();
    drop(f);
    std::fs::rename(&tmp, path).unwrap();
}
fn write_json(path: &str, v: &Value) {
    write_atomic(path, &serde_json::to_vec_pretty(v).unwrap());
}

fn query_self_vram_mib() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"])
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

// ─── Data ───────────────────────────────────────────────────────────────────

struct Shards {
    maps: Vec<memmap2::Mmap>,
    lens: Vec<usize>,
    vc: Vec<u64>,
}

impl Shards {
    fn open(dir: &str) -> Self {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "u16"))
            .collect();
        paths.sort();
        let mut maps = Vec::new();
        let mut lens = Vec::new();
        for p in &paths {
            let f = std::fs::File::open(p).unwrap();
            let m = unsafe { memmap2::Mmap::map(&f).unwrap() };
            lens.push(m.len() / 2);
            maps.push(m);
        }
        assert!(!maps.is_empty(), "no shards in {dir}");
        let mut vc = vec![0u64];
        for &n in &lens {
            vc.push(vc.last().unwrap() + n.saturating_sub(T) as u64);
        }
        Shards { maps, lens, vc }
    }
    fn tok(&self, f: usize, i: usize) -> u16 {
        let m = &self.maps[f];
        u16::from_le_bytes([m[2 * i], m[2 * i + 1]])
    }
    fn n_windows(&self) -> u64 {
        *self.vc.last().unwrap()
    }
    /// Window of T+1 tokens.
    fn window(&self, widx: u64) -> Vec<u16> {
        let f = self.vc.partition_point(|&c| c <= widx) - 1;
        let start = (widx - self.vc[f]) as usize;
        debug_assert!(start + T + 1 <= self.lens[f]);
        (start..start + T + 1).map(|i| self.tok(f, i)).collect()
    }
    /// Frequency ranks 50..3050 (EOT excluded) over all tokens: the world alphabet pool.
    fn freq_pool(&self) -> Vec<u16> {
        let mut cnt = vec![0u64; V];
        for (f, &n) in self.lens.iter().enumerate() {
            for i in 0..n {
                cnt[self.tok(f, i) as usize] += 1;
            }
        }
        let mut ids: Vec<usize> = (0..V).filter(|&i| i != EOT).collect();
        ids.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]).then(a.cmp(&b)));
        ids[50..3050].iter().map(|&i| i as u16).collect()
    }
}

// ─── Model + engines ────────────────────────────────────────────────────────

fn bcfg(layers: usize, eval_mode: bool) -> BackboneCfg {
    BackboneCfg {
        vocab: V,
        d_model: D,
        layers,
        n_q_heads: 4,
        n_kv_heads: 1,
        ffh: FF,
        seq: T,
        batch: B,
        rope_base: 10000.0,
        eot: Some(EOT),
        qk_norm: true,
        val_res: true,
        gated_attn: true,
        attn_res_blocks: 2,
        ar_sparse: false,
        ar_barriers: true,
        eval_mode,
    }
}

fn compile_prog(
    rt: &Runtime,
    g: &TensorGraph,
    outs: &[TensorId],
    barriers: &[TensorId],
    inputs: &[Vec<f32>],
    native: bool,
    stabilize: bool,
) -> (Program, Vec<TensorId>) {
    let (cg, couts) = if stabilize {
        compile_with_barriers(g, outs, barriers)
    } else {
        let all: Vec<TensorId> = outs.iter().chain(barriers).copied().collect();
        let (g, o) = g.substitute_maps(&all);
        let (g, o) = g.eliminate_common(&o);
        let (g, o) = g.merge_siblings(&o);
        let (g, o) = g.relayout(&o);
        let (g, o) = g.merge_reduce_dims(&o);
        let (g, o) = g.split_reduce_dims(&o);
        let (mut g, mut o) = (g, o);
        g.schedule_auto(&o);
        o.truncate(outs.len());
        (g, o)
    };
    let program = cg.to_cuda_with(&couts, native);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    (Program::new(rt, program, &refs), couts)
}

fn zeros_inputs(g: &TensorGraph) -> Vec<Vec<f32>> {
    let mut v: Vec<Vec<f32>> = Vec::new();
    for node in g.nodes() {
        if let Op::Input(k) = node.op {
            if v.len() <= k {
                v.resize(k + 1, Vec::new());
            }
            v[k] = vec![0.0; numel(&node.shape)];
        }
    }
    v
}

fn init_tensor(m: &ParamMeta, layers: usize, rng: &mut Rng) -> Vec<f32> {
    let n: usize = m.shape.iter().product();
    let resid_std = 0.02 / (2.0 * layers as f64).sqrt();
    if m.name == "emb" {
        (0..n).map(|_| (0.02 * rng.normal()) as f32).collect()
    } else if m.name == "final_norm"
        || m.name.ends_with(".rms1")
        || m.name.ends_with(".rms2")
        || m.name.ends_with(".q_norm")
        || m.name.ends_with(".k_norm")
    {
        vec![1.0; n]
    } else if m.name.ends_with(".val_res_logit") {
        vec![-2.0; n]
    } else if m.name.ends_with(".ar_attn") || m.name.ends_with(".ar_mlp") || m.name == "ar_final" {
        vec![0.0; n]
    } else if m.is_resid_out {
        (0..n).map(|_| (resid_std * rng.normal()) as f32).collect()
    } else {
        (0..n).map(|_| (0.02 * rng.normal()) as f32).collect()
    }
}

fn init_weights(metas: &[ParamMeta], layers: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = Rng::at(seed, 7, 0);
    metas.iter().map(|m| init_tensor(m, layers, &mut rng)).collect()
}

#[derive(Clone)]
struct Model {
    layers: usize,
    w: Vec<Vec<f32>>,
}

struct FwdOut {
    nll: Vec<f32>,
    correct: Vec<f32>,
    hidden: Vec<f32>,
    ebar: Vec<f32>,
}

struct Engine {
    layers: usize,
    metas: Vec<ParamMeta>,
    micro: Program,
    m_couts: Vec<TensorId>,
    m_tok: TensorId,
    m_tgt: TensorId,
    m_ht: TensorId,
    m_hw: TensorId,
    m_hb: TensorId,
    m_hyper: TensorId,
    m_p: Vec<TensorId>,
    m_acc: Vec<TensorId>,
    m_acc_swaps: Vec<(TensorId, TensorId)>,
    opt: Program,
    o_couts: Vec<TensorId>,
    o_hyper: TensorId,
    o_g: Vec<TensorId>,
    o_swaps: Vec<(TensorId, TensorId)>,
    o_p: Vec<TensorId>,
    o_m: Vec<TensorId>,
    o_v: Vec<TensorId>,
    m_sizes: Vec<usize>,
    v_sizes: Vec<usize>,
    fwd: Program,
    f_couts: Vec<TensorId>,
    f_tok: TensorId,
    f_tgt: TensorId,
    f_delta: TensorId,
    f_p: Vec<TensorId>,
    fwd_loaded: u64,
    compile_s: f64,
}

impl Engine {
    fn new(rt: &Runtime, layers: usize) -> Self {
        let t0 = Instant::now();
        let inp = |p: &Program, gr: &TensorGraph, t: TensorId| p.input(input_index(gr, t));
        // micro (forward + backward + grad "accumulation" with accum 1)
        let mg = lm_micro_grad(&bcfg(layers, false));
        let lm = &mg.lm;
        let g = &lm.graph;
        let metas = lm.metas.clone();
        let mut min = zeros_inputs(g);
        for (t, vals) in &lm.consts {
            min[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
        }
        let (micro, m_couts) = compile_prog(rt, g, &mg.outputs(), &lm.boundaries, &min, true, true);
        drop(min);
        let m_tok = inp(&micro, g, lm.tokens);
        let m_tgt = inp(&micro, g, lm.targets);
        let m_ht = inp(&micro, g, lm.hid_tgt.unwrap());
        let m_hw = inp(&micro, g, lm.hid_w.unwrap());
        let m_hb = inp(&micro, g, lm.hid_wb.unwrap());
        let m_hyper = inp(&micro, g, mg.hyper);
        let m_p: Vec<TensorId> = lm.params.iter().map(|&p| inp(&micro, g, p)).collect();
        let m_acc: Vec<TensorId> = mg.acc_in.iter().map(|&a| inp(&micro, g, a)).collect();
        let m_acc_swaps = m_acc.iter().enumerate().map(|(i, &a)| (a, m_couts[1 + i])).collect();
        // optimizer
        let og = lm_opt_step(&metas, OptKind::NorMuon, OrthKind::Ps255, 0.9, 0.95, 0.95, 1e-8);
        let ogr = &og.graph;
        let oin = zeros_inputs(ogr);
        let (opt, o_couts) = compile_prog(rt, ogr, &og.outputs(), &og.barriers, &oin, true, false);
        drop(oin);
        let o_hyper = inp(&opt, ogr, og.hyper);
        let o_g: Vec<TensorId> = og.grads.iter().map(|&x| inp(&opt, ogr, x)).collect();
        let n = og.states.len();
        let nd = ir::LmOptStep::N_DIAG;
        let o_swaps = og
            .states
            .iter()
            .enumerate()
            .flat_map(|(i, s)| [(s.p, o_couts[nd + i]), (s.m, o_couts[nd + n + i]), (s.v, o_couts[nd + 2 * n + i])])
            .map(|(src, new)| (inp(&opt, ogr, src), new))
            .collect();
        let o_p = og.states.iter().map(|s| inp(&opt, ogr, s.p)).collect();
        let o_m = og.states.iter().map(|s| inp(&opt, ogr, s.m)).collect();
        let o_v = og.states.iter().map(|s| inp(&opt, ogr, s.v)).collect();
        let m_sizes = og.m_shapes.iter().map(|s| s.iter().product()).collect();
        let v_sizes = og.v_shapes.iter().map(|s| s.iter().product()).collect();
        // forward / eval
        let ev = lm_forward(&bcfg(layers, true));
        let eg = &ev.graph;
        let mut ein = zeros_inputs(eg);
        for (t, vals) in &ev.consts {
            ein[input_index(eg, *t)] = vals.iter().map(|&x| x as f32).collect();
        }
        // every computed node must reach an output (a dead node compiles to a faulting kernel, NOTES.md)
        let outs = [ev.nll, ev.correct.unwrap(), ev.hidden, ev.ebar.unwrap(), ev.loss];
        let (fwd, f_couts) = compile_prog(rt, eg, &outs, &ev.boundaries, &ein, true, true);
        drop(ein);
        let f_tok = inp(&fwd, eg, ev.tokens);
        let f_tgt = inp(&fwd, eg, ev.targets);
        let f_delta = inp(&fwd, eg, ev.delta.unwrap());
        let f_p = ev.params.iter().map(|&p| inp(&fwd, eg, p)).collect();
        assert_eq!(ev.metas.len(), metas.len());
        let compile_s = t0.elapsed().as_secs_f64();
        println!("engine {layers}L compiled in {compile_s:.1}s ({} tensors)", metas.len());
        Engine {
            layers,
            metas,
            micro,
            m_couts,
            m_tok,
            m_tgt,
            m_ht,
            m_hw,
            m_hb,
            m_hyper,
            m_p,
            m_acc,
            m_acc_swaps,
            opt,
            o_couts,
            o_hyper,
            o_g,
            o_swaps,
            o_p,
            o_m,
            o_v,
            m_sizes,
            v_sizes,
            fwd,
            f_couts,
            f_tok,
            f_tgt,
            f_delta,
            f_p,
            fwd_loaded: u64::MAX,
            compile_s,
        }
    }

    fn n_params(&self) -> usize {
        self.metas.iter().map(|m| m.shape.iter().product::<usize>()).sum()
    }

    /// Load weights into the forward program (`tag` avoids reloading identical weights).
    fn load_fwd(&mut self, rt: &Runtime, m: &Model, tag: u64) {
        assert_eq!(m.layers, self.layers);
        if tag != u64::MAX && tag == self.fwd_loaded {
            return;
        }
        for (i, &p) in self.f_p.iter().enumerate() {
            self.fwd.write(rt, p, &m.w[i]);
        }
        self.fwd_loaded = tag;
    }

    fn fwd_batch(&self, rt: &Runtime, x: &[f32], y: &[f32], delta: &[f32], want_h: bool, want_e: bool) -> FwdOut {
        self.fwd.write(rt, self.f_tok, x);
        self.fwd.write(rt, self.f_tgt, y);
        self.fwd.write(rt, self.f_delta, delta);
        self.fwd.run(rt);
        FwdOut {
            nll: self.fwd.read(rt, self.f_couts[0]),
            correct: self.fwd.read(rt, self.f_couts[1]),
            hidden: if want_h { self.fwd.read(rt, self.f_couts[2]) } else { Vec::new() },
            ebar: if want_e { self.fwd.read(rt, self.f_couts[3]) } else { Vec::new() },
        }
    }

    /// Load weights into the train programs and reset the optimizer state to zero.
    fn load_train(&mut self, rt: &Runtime, m: &Model) {
        assert_eq!(m.layers, self.layers);
        for i in 0..self.m_p.len() {
            self.micro.write(rt, self.m_p[i], &m.w[i]);
            self.opt.write(rt, self.o_p[i], &m.w[i]);
            self.opt.write(rt, self.o_m[i], &vec![0.0; self.m_sizes[i]]);
            self.opt.write(rt, self.o_v[i], &vec![0.0; self.v_sizes[i]]);
        }
        self.fwd_loaded = u64::MAX;
    }

    fn read_train(&self, rt: &Runtime) -> Model {
        Model { layers: self.layers, w: self.o_p.iter().map(|&p| self.opt.read(rt, p)).collect() }
    }

    /// One optimizer step; `t` = 1-based step since the optimizer state was reset.
    #[allow(clippy::too_many_arguments)]
    fn train_step(
        &mut self,
        rt: &Runtime,
        x: &[f32],
        y: &[f32],
        ht: &[f32],
        hs: f32,
        hb: f32,
        freeze_emb: bool,
        t: usize,
        lr: f64,
        adam_lr: f64,
        wd: f64,
    ) -> (f32, f32) {
        self.micro.write(rt, self.m_tok, x);
        self.micro.write(rt, self.m_tgt, y);
        self.micro.write(rt, self.m_ht, ht);
        self.micro.write(rt, self.m_hw, &[hs]);
        self.micro.write(rt, self.m_hb, &[hb]);
        self.micro.write(rt, self.m_hyper, &[0.0, 1.0]);
        self.micro.run(rt);
        let loss = self.micro.read(rt, self.m_couts[0])[0];
        assert!(loss.is_finite(), "non-finite loss");
        for &(a, b) in &self.m_acc_swaps {
            self.micro.swap(a, b);
        }
        for i in 0..self.o_g.len() {
            self.opt.copy(rt, self.o_g[i], &self.micro, self.m_acc[i]);
        }
        let ti = t as i32;
        let hyp = [
            (1.0 - 0.9f64.powi(ti)) as f32,
            (1.0 - 0.95f64.powi(ti)) as f32,
            lr as f32,
            1.0,
            wd as f32,
            adam_lr as f32,
        ];
        self.opt.write(rt, self.o_hyper, &hyp);
        self.opt.run(rt);
        let gsq = self.opt.read(rt, self.o_couts[0])[0];
        assert!(gsq.is_finite(), "non-finite grad");
        for &(a, b) in &self.o_swaps {
            self.opt.swap(a, b);
        }
        // freeze_emb (amendment v2 M1b): the forward keeps the frozen emb (param 0); the caller restores
        // w[0] after read_train (the opt-side copy of emb is never used)
        for i in (freeze_emb as usize)..self.m_p.len() {
            self.micro.copy(rt, self.m_p[i], &self.opt, self.o_p[i]);
        }
        (loss, gsq.sqrt())
    }
}

struct Engines<'a> {
    rt: &'a Runtime,
    map: HashMap<usize, Engine>,
}
impl<'a> Engines<'a> {
    fn get(&mut self, layers: usize) -> &mut Engine {
        let rt = self.rt;
        self.map.entry(layers).or_insert_with(|| Engine::new(rt, layers))
    }
}

// ─── Growth (tau3) ──────────────────────────────────────────────────────────

fn layer_of(name: &str) -> Option<(usize, String)> {
    let rest = name.strip_prefix('l')?;
    let dot = rest.find('.')?;
    let l: usize = rest[..dot].parse().ok()?;
    Some((l, rest[dot + 1..].to_string()))
}

/// Insert one zero-output layer at the end of each of the 2 depth blocks.
fn grow(m: &Model, old: &[ParamMeta], new: &[ParamMeta], seed: u64, tag: u64) -> Model {
    let (lo, ln) = (m.layers, m.layers + 2);
    let (po, pn) = (lo / 2, ln / 2);
    let mut by_name: HashMap<String, &Vec<f32>> = HashMap::new();
    for (meta, w) in old.iter().zip(&m.w) {
        by_name.insert(meta.name.clone(), w);
    }
    let mut rng = Rng::at(seed, 0x6120, tag);
    let w = new
        .iter()
        .map(|meta| {
            if let Some((l, suffix)) = layer_of(&meta.name) {
                let (blk, i) = (l / pn, l % pn);
                if i == pn - 1 {
                    // new layer
                    if suffix == "wo" || suffix == "w_down" {
                        return vec![0.0; meta.shape.iter().product()];
                    }
                    return init_tensor(meta, ln, &mut rng);
                }
                let lold = blk * po + i;
                let key = format!("l{lold}.{suffix}");
                return by_name.get(&key).unwrap_or_else(|| panic!("missing {key}")).to_vec();
            }
            by_name.get(&meta.name).unwrap_or_else(|| panic!("missing {}", meta.name)).to_vec()
        })
        .collect();
    Model { layers: ln, w }
}

// ─── Forward helpers ────────────────────────────────────────────────────────

/// Run `seqs` (each T+1 tokens: input = [..T], target = tgts[1..]) through the eval graph.
fn forward_seqs(
    eng: &Engine,
    rt: &Runtime,
    seqs: &[&[u16]],
    tgts: &[&[u16]],
    deltas: Option<&[Vec<f32>]>,
    want_h: bool,
    want_e: bool,
    fl: &mut Flops,
) -> Vec<FwdOut> {
    let n = seqs.len();
    let mut outs = Vec::with_capacity(n);
    let zero = vec![0f32; B * T * D];
    let mut x = vec![0f32; B * T];
    let mut y = vec![0f32; B * T];
    let mut dl = vec![0f32; B * T * D];
    for b0 in (0..n).step_by(B) {
        for bi in 0..B {
            let s = (b0 + bi).min(n - 1);
            for t in 0..T {
                x[bi * T + t] = seqs[s][t] as f32;
                y[bi * T + t] = tgts[s][t + 1] as f32;
            }
            if let Some(ds) = deltas {
                dl[bi * T * D..(bi + 1) * T * D].copy_from_slice(&ds[s]);
            }
        }
        let o = eng.fwd_batch(rt, &x, &y, if deltas.is_some() { &dl } else { &zero }, want_h, want_e);
        fl.fwd(eng.layers, B * T);
        for bi in 0..B.min(n - b0) {
            outs.push(FwdOut {
                nll: o.nll[bi * T..(bi + 1) * T].to_vec(),
                correct: o.correct[bi * T..(bi + 1) * T].to_vec(),
                hidden: if want_h { o.hidden[bi * T * D..(bi + 1) * T * D].to_vec() } else { Vec::new() },
                ebar: if want_e { o.ebar[bi * T * D..(bi + 1) * T * D].to_vec() } else { Vec::new() },
            });
        }
    }
    outs
}

fn rule_acc(seqs: &[Seq], outs: &[FwdOut]) -> f64 {
    let (mut c, mut n) = (0.0f64, 0.0f64);
    for (s, o) in seqs.iter().zip(outs) {
        for t in 0..T {
            if s.rule[t] {
                c += o.correct[t] as f64;
                n += 1.0;
            }
        }
    }
    c / n.max(1.0)
}

// ─── FLOPs accounting (PREREG sec. 6) ───────────────────────────────────────

#[derive(Default, Clone)]
struct Flops {
    fwd_tok: HashMap<usize, u64>,
    train_tok: HashMap<usize, u64>,
    tau1_obs: u64,
    tau1_pred: u64,
    tau1_release: u64,
    cpu_logit_tok: u64,
}
fn layer_matrix_params() -> f64 {
    (D * D + 64 * D + 64 * D + D * D + 4 * D + 3 * FF * D) as f64
}
fn fwd_flops_per_tok(layers: usize, eval_graph: bool) -> f64 {
    let l = layers as f64;
    2.0 * (l * layer_matrix_params() + (V * D) as f64)
        + 4.0 * l * (T * D) as f64
        + if eval_graph { 2.0 * (V * D) as f64 } else { 0.0 }
}
impl Flops {
    fn fwd(&mut self, layers: usize, tok: usize) {
        *self.fwd_tok.entry(layers).or_default() += tok as u64;
    }
    fn train(&mut self, layers: usize, tok: usize) {
        *self.train_tok.entry(layers).or_default() += tok as u64;
    }
    fn total(&self) -> f64 {
        // dense r x d fast state + 512 x 1024 lag-key projection per op (amendment v2)
        let (r, d) = (KEY_R as f64, D as f64);
        let key = 2.0 * r * 4.0 * d;
        self.fwd_tok.iter().map(|(&l, &n)| n as f64 * fwd_flops_per_tok(l, true)).sum::<f64>()
            + self.train_tok.iter().map(|(&l, &n)| n as f64 * 3.0 * fwd_flops_per_tok(l, false)).sum::<f64>()
            + self.tau1_obs as f64 * (key + 14.0 * r * d + 4.0 * r * r)
            + self.tau1_pred as f64 * (key + 6.0 * r * d)
            + self.tau1_release as f64 * (key + 12.0 * r * d + 4.0 * r * r)
            + self.cpu_logit_tok as f64 * 2.0 * (V * D) as f64
    }
    fn json(&self) -> Value {
        let m = |h: &HashMap<usize, u64>| {
            let mut v: Vec<(usize, u64)> = h.iter().map(|(&a, &b)| (a, b)).collect();
            v.sort();
            json!(v.iter().map(|(l, n)| json!({"layers": l, "tokens": n})).collect::<Vec<_>>())
        };
        json!({
            "fwd_tokens": m(&self.fwd_tok),
            "train_tokens": m(&self.train_tok),
            "tau1_obs": self.tau1_obs,
            "tau1_pred": self.tau1_pred,
            "tau1_release": self.tau1_release,
            "cpu_logit_tokens": self.cpu_logit_tok,
            "total_flops": self.total(),
        })
    }
    fn add(&mut self, o: &Flops) {
        for (&l, &n) in &o.fwd_tok {
            *self.fwd_tok.entry(l).or_default() += n;
        }
        for (&l, &n) in &o.train_tok {
            *self.train_tok.entry(l).or_default() += n;
        }
        self.tau1_obs += o.tau1_obs;
        self.tau1_pred += o.tau1_pred;
        self.tau1_release += o.tau1_release;
        self.cpu_logit_tok += o.cpu_logit_tok;
    }
}

// ─── Checkpoints ────────────────────────────────────────────────────────────

fn save_model(path: &str, m: &Model, meta: Value) {
    let mut bytes = Vec::with_capacity(4 * m.w.iter().map(|w| w.len()).sum::<usize>());
    for w in &m.w {
        assert!(w.iter().all(|x| x.is_finite()), "non-finite weights");
        for x in w {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    write_atomic(path, &bytes);
    let mut meta = meta;
    meta["layers"] = json!(m.layers);
    meta["sizes"] = json!(m.w.iter().map(|w| w.len()).collect::<Vec<_>>());
    write_json(&format!("{path}.json"), &meta);
}

fn load_model(path: &str) -> Option<Model> {
    let meta: Value = serde_json::from_str(&std::fs::read_to_string(format!("{path}.json")).ok()?).ok()?;
    let raw = std::fs::read(path).ok()?;
    let sizes: Vec<usize> = meta["sizes"].as_array()?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
    assert_eq!(raw.len(), 4 * sizes.iter().sum::<usize>());
    let mut off = 0;
    let w = sizes
        .iter()
        .map(|&n| {
            let t = raw[off..off + 4 * n].chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            off += 4 * n;
            t
        })
        .collect();
    Some(Model { layers: meta["layers"].as_u64()? as usize, w })
}

// ─── Base data, val ─────────────────────────────────────────────────────────

struct Data {
    train: Shards,
    val_windows: Vec<Vec<u16>>,
    pool: Vec<u16>,
}

impl Data {
    fn open() -> Self {
        let train = Shards::open(&format!("{DATA}/phase1"));
        let val = Shards::open(&format!("{DATA}/val"));
        let nv = val.n_windows();
        let val_windows = (0..N_VAL).map(|i| val.window(nv * i as u64 / N_VAL as u64)).collect();
        let t0 = Instant::now();
        let pool = train.freq_pool();
        println!("data: {} train windows, pool {} tokens ({:.1}s)", train.n_windows(), pool.len(), t0.elapsed().as_secs_f64());
        Data { train, val_windows, pool }
    }
    fn base_window(&self, rng: &mut Rng) -> Vec<u16> {
        self.train.window(rng.next() % self.train.n_windows())
    }
}

fn val_nll(eng: &mut Engine, rt: &Runtime, m: &Model, data: &Data, fl: &mut Flops) -> f64 {
    eng.load_fwd(rt, m, u64::MAX);
    let seqs: Vec<&[u16]> = data.val_windows.iter().map(|w| w.as_slice()).collect();
    let outs = forward_seqs(eng, rt, &seqs, &seqs, None, false, false, fl);
    let (mut s, mut n) = (0.0f64, 0.0f64);
    for (w, o) in data.val_windows.iter().zip(&outs) {
        for t in 0..T {
            if w[t] as usize != EOT {
                s += o.nll[t] as f64;
                n += 1.0;
            }
        }
    }
    s / n
}

/// Fill CE weights for a batch: mean over non-EOT input positions (backbone_bench's mask).
fn fill_batch(rows: &[Vec<u16>], x: &mut [f32], y: &mut [f32], cw: &mut [f32]) {
    let mut cnt = 0usize;
    for (bi, w) in rows.iter().enumerate() {
        for t in 0..T {
            x[bi * T + t] = w[t] as f32;
            y[bi * T + t] = w[t + 1] as f32;
            let ok = w[t] as usize != EOT;
            cw[bi * T + t] = if ok { 1.0 } else { 0.0 };
            cnt += ok as usize;
        }
    }
    let inv = 1.0 / cnt.max(1) as f32;
    cw.iter_mut().for_each(|c| *c *= inv);
}

// ─── Pretraining ────────────────────────────────────────────────────────────

fn pretrain(engs: &mut Engines, data: &Data, layers: usize, steps: usize, seed: u64) -> (Model, Value) {
    let path = format!("{OUT}/runs/s{seed}/pre_{layers}L_{steps}.bin");
    if let Some(m) = load_model(&path) {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(format!("{path}.json")).unwrap()).unwrap();
        println!("loaded {path}");
        return (m, meta);
    }
    let rt = engs.rt;
    let eng = engs.get(layers);
    let mut m = Model { layers, w: init_weights(&eng.metas, layers, seed) };
    let mut fl = Flops::default();
    let t0 = Instant::now();
    let mut log = Vec::new();
    if steps > 0 {
        eng.load_train(rt, &m);
        let warm = (steps / 5).min(100).max(1);
        let start = (0.8 * steps as f64) as usize;
        let (mut x, mut y, mut cw) = (vec![0f32; B * T], vec![0f32; B * T], vec![0f32; B * T]);
        let ht = vec![0f32; B * T * D];
        let hw = vec![0f32; B * T];
        for s in 0..steps {
            let mult = if s < warm {
                (s + 1) as f64 / warm as f64
            } else if s < start {
                1.0
            } else {
                let p = (s - start) as f64 / (steps - start).max(1) as f64;
                0.1 + 0.9 * (1.0 - p.sqrt())
            };
            let mut rng = Rng::at(seed, 1, s as u64);
            let rows: Vec<Vec<u16>> = (0..B).map(|_| data.base_window(&mut rng)).collect();
            fill_batch(&rows, &mut x, &mut y, &mut cw);
            let (loss, gn) = eng.train_step(rt, &x, &y, &ht, 0.0, 0.0, false, s + 1, 3e-3 * mult, 2e-3 * mult, 0.1);
            fl.train(layers, B * T);
            if (s + 1) % 100 == 0 || s == 0 || s + 1 == steps {
                println!("pretrain {layers}L s{seed} step {} loss {loss:.4} gn {gn:.3} ({:.0}s)", s + 1, t0.elapsed().as_secs_f64());
                log.push(json!({"step": s + 1, "loss": loss, "grad_norm": gn}));
            }
        }
        m = eng.read_train(rt);
    }
    let val = val_nll(eng, rt, &m, data, &mut Flops::default());
    let meta = json!({
        "seed": seed, "layers": layers, "steps": steps, "val_nll": val,
        "wall_s": t0.elapsed().as_secs_f64(), "flops": fl.json(), "log": log,
        "n_params": eng.n_params(),
    });
    println!("pretrain {layers}L {steps} s{seed}: val {val:.4}");
    save_model(&path, &m, meta.clone());
    (m, meta)
}

// ─── Fast state (tau1) ──────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct Tau1Hp {
    beta: f64,
    mu_base: f64,
    /// prior precision scale of the dense Bierman factor (P0 = d_init I)
    d_init: f64,
    key: KeyMode,
}

/// Dense r=512 3-bank Bierman fast state with causal multi-lag keys (amendment v2, M3).
struct Fast {
    bank: DenseBank,
    kp: LagKey,
    beta: f64,
}

impl Fast {
    fn new(seed: u64, hp: &Tau1Hp) -> Self {
        let mut rng = Rng::at(seed, 0x4E75, 1);
        let cfg = DenseCfg { mu_base: hp.mu_base, d_init: hp.d_init, ..DenseCfg::new(KEY_R, D) };
        Fast { bank: DenseBank::new(cfg), kp: LagKey::new(KEY_R, D, hp.key, || rng.normal()), beta: hp.beta }
    }
    /// Key at position t of one sequence hidden `[T * D]`.
    fn keys_at(&self, h: &[f32], t: usize) -> Vec<f64> {
        self.kp.key(h, t)
    }
    /// `deltas` for many sequences, in parallel threads (same values).
    fn deltas_many(&self, hs: &[Vec<f32>], fl: &mut Flops) -> Vec<Vec<f32>> {
        fl.tau1_pred += (hs.len() * T) as u64;
        par_map(hs, |h| self.deltas(h, &mut Flops::default()))
    }
    /// beta * W_eff^T k(h) for every position of one sequence's hidden `[T * D]`.
    fn deltas(&self, h: &[f32], fl: &mut Flops) -> Vec<f32> {
        let mut out = vec![0f32; T * D];
        let mut p = vec![0f64; D];
        for t in 0..T {
            let k = self.keys_at(h, t);
            self.bank.predict(&k, &mut p);
            for o in 0..D {
                out[t * D + o] = (self.beta * p[o]) as f32;
            }
        }
        fl.tau1_pred += T as u64;
        out
    }
}

struct WakeOut {
    /// Prequential waking accuracy (rule positions, vs clean) per beta and per chunk of 8 seqs.
    chunk_acc: Vec<Vec<f64>>,
    acc: Vec<f64>,
    acc_w0: f64,
    chunk_err: Vec<f64>,
    hidden: Vec<Vec<f32>>,
    secs: f64,
}

/// Map over items in up to PAR_THREADS scoped threads (order preserved).
const PAR_THREADS: usize = 8;
fn par_map<I: Sync, O: Send>(items: &[I], f: impl Fn(&I) -> O + Sync) -> Vec<O> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let chunk = n.div_ceil(PAR_THREADS);
    std::thread::scope(|sc| {
        let hs: Vec<_> = items.chunks(chunk).map(|c| { let f = &f; sc.spawn(move || c.iter().map(f).collect::<Vec<O>>()) }).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Online RLS over every position of a day's stream (in order), from pass-1 hidden/ebar.
/// Returns the prequential (pre-write) raw deltas W_eff^T k per sequence and the RLS error per chunk.
fn rls_day(fast: &mut Fast, seqs: &[Seq], p1: &[FwdOut], emb: &[f32]) -> (Vec<Vec<f32>>, Vec<f64>) {
    let mut raw: Vec<Vec<f32>> = Vec::with_capacity(seqs.len());
    let mut chunk_err = vec![0.0; 8];
    let per_chunk = seqs.len().div_ceil(8);
    let mut p = vec![0f64; D];
    let mut r = vec![0f64; D];
    // keys depend only on the pass-1 hidden: computed up front in parallel, the RLS itself stays sequential
    let keys: Vec<Vec<Vec<f64>>> = { let kp = &fast.kp; par_map(p1, |o| (0..T).map(|t| kp.key(&o.hidden, t)).collect()) };
    for (si, (s, o)) in seqs.iter().zip(p1).enumerate() {
        let mut d = vec![0f32; T * D];
        for t in 0..T {
            let k = &keys[si][t];
            fast.bank.predict(k, &mut p);
            for j in 0..D {
                d[t * D + j] = p[j] as f32;
            }
            // target: unit embedding of the observed token minus E_p[unit embedding]
            let y = s.obs[t + 1] as usize;
            let ey = &emb[y * D..(y + 1) * D];
            let ny = ey.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt().max(1e-12);
            for j in 0..D {
                r[j] = ey[j] as f64 / ny - o.ebar[t * D + j] as f64;
            }
            let e = fast.bank.observe(k, &r);
            chunk_err[(si / per_chunk).min(7)] += e / (per_chunk * T) as f64;
        }
        raw.push(d);
    }
    (raw, chunk_err)
}

/// Pass 2: waking accuracy (overall and per chunk of 8 seqs) for each beta.
#[allow(clippy::too_many_arguments)]
fn wake_pass2(eng: &Engine, rt: &Runtime, seqs: &[Seq], raw: &[Vec<f32>], betas: &[f64], fl: &mut Flops) -> (Vec<f64>, Vec<Vec<f64>>) {
    let obs: Vec<&[u16]> = seqs.iter().map(|s| s.obs.as_slice()).collect();
    let clean: Vec<&[u16]> = seqs.iter().map(|s| s.clean.as_slice()).collect();
    let per_chunk = seqs.len().div_ceil(8);
    let mut chunk_acc = Vec::new();
    let mut acc = Vec::new();
    for &beta in betas {
        let ds: Vec<Vec<f32>> = raw.iter().map(|d| d.iter().map(|&x| x * beta as f32).collect()).collect();
        let p2 = forward_seqs(eng, rt, &obs, &clean, Some(&ds), false, false, fl);
        let ch: Vec<f64> = (0..8)
            .map(|c| {
                let lo = c * per_chunk;
                let hi = ((c + 1) * per_chunk).min(seqs.len());
                rule_acc(&seqs[lo..hi], &p2[lo..hi])
            })
            .collect();
        acc.push(rule_acc(seqs, &p2));
        chunk_acc.push(ch);
    }
    (acc, chunk_acc)
}

/// One waking day: pass 1 (W=0) -> online RLS over every position in stream order -> pass 2
/// (with the online deltas, one pass per beta in `betas`).
fn wake(
    eng: &mut Engine,
    rt: &Runtime,
    m: &Model,
    tag: u64,
    fast: &mut Fast,
    seqs: &[Seq],
    betas: &[f64],
    fl: &mut Flops,
) -> WakeOut {
    let t0 = Instant::now();
    eng.load_fwd(rt, m, tag);
    let obs: Vec<&[u16]> = seqs.iter().map(|s| s.obs.as_slice()).collect();
    let clean: Vec<&[u16]> = seqs.iter().map(|s| s.clean.as_slice()).collect();
    let p1 = forward_seqs(eng, rt, &obs, &clean, None, true, true, fl);
    let acc_w0 = rule_acc(seqs, &p1);
    let (raw, chunk_err) = rls_day(fast, seqs, &p1, &m.w[0]);
    fl.tau1_obs += (seqs.len() * T) as u64;
    fl.tau1_pred += (seqs.len() * T) as u64;
    let (acc, chunk_acc) = wake_pass2(eng, rt, seqs, &raw, betas, fl);
    WakeOut {
        chunk_acc,
        acc,
        acc_w0,
        chunk_err,
        hidden: p1.into_iter().map(|o| o.hidden).collect(),
        secs: t0.elapsed().as_secs_f64(),
    }
}

/// Rule accuracy of world eval sets, at W=0 or with the frozen fast state.
fn eval_world(eng: &mut Engine, rt: &Runtime, m: &Model, tag: u64, seqs: &[Seq], fast: Option<&Fast>, fl: &mut Flops) -> f64 {
    eng.load_fwd(rt, m, tag);
    let toks: Vec<&[u16]> = seqs.iter().map(|s| s.clean.as_slice()).collect();
    match fast {
        None => rule_acc(seqs, &forward_seqs(eng, rt, &toks, &toks, None, false, false, fl)),
        Some(f) => {
            let p1 = forward_seqs(eng, rt, &toks, &toks, None, true, false, fl);
            let hs: Vec<Vec<f32>> = p1.into_iter().map(|o| o.hidden).collect();
            let ds = f.deltas_many(&hs, fl);
            rule_acc(seqs, &forward_seqs(eng, rt, &toks, &toks, Some(&ds), false, false, fl))
        }
    }
}

// ─── Main entry points ──────────────────────────────────────────────────────

mod evolve;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("help");
    match mode {
        "selftest_ab" => evolve::selftest_ab(args.get(2).map(|s| s.as_str()).unwrap_or(&format!("{OUT}/selftest_ab.json"))),
        "pretrain" => evolve::run_pretrain(args[2].parse().unwrap()),
        "selftest_cd" => {
            let seed: u64 = args[2].parse().unwrap();
            evolve::selftest_cd(seed, args.get(3).map(|s| s.as_str()).unwrap_or(&format!("{OUT}/selftest_cd_s{seed}.json")))
        }
        "tune1" => {
            let seed: u64 = args[2].parse().unwrap();
            evolve::tune1(seed, args.get(3).map(|s| s.as_str()).unwrap_or(&format!("{OUT}/tune1_s{seed}.json")))
        }
        "dbg_fwd" => dbg_fwd(&args[2]),
        "arms" => evolve::run_arms(args[2].parse().unwrap(), &args[3], &args[4]),
        _ => eprintln!("usage: mu_evolve selftest_ab|pretrain <seed>|selftest_cd <seed>|tune1 <seed>|arms <seed> <arms> <tag>"),
    }
}

/// Debug: compile the eval graph with a subset of outputs ("n", "c", "h", "e") and run it once.
pub fn dbg_fwd(outs_s: &str) {
    let rt = Runtime::cuda().expect("CUDA");
    let ev = lm_forward(&bcfg(8, std::env::var("MU_DBG_TRAIN").is_err()));
    let eg = &ev.graph;
    let mut ein = zeros_inputs(eg);
    for (t, vals) in &ev.consts {
        ein[input_index(eg, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let metas = &ev.metas;
    let w = init_weights(metas, 8, 1);
    for (i, &p) in ev.params.iter().enumerate() {
        ein[input_index(eg, p)] = w[i].clone();
    }
    let mut outs = Vec::new();
    for ch in outs_s.chars() {
        outs.push(match ch {
            'n' => ev.nll,
            'c' => ev.correct.unwrap(),
            'h' => ev.hidden,
            'e' => ev.ebar.unwrap(),
            'l' => ev.loss,
            _ => panic!(),
        });
    }
    let (p, c) = compile_prog(&rt, eg, &outs, &ev.boundaries, &ein, true, std::env::var("MU_NOSTAB").is_err());
    p.run(&rt);
    for (i, &o) in c.iter().enumerate() {
        let v = p.read(&rt, o);
        println!("dbg_fwd {outs_s} out {i}: len {} first {}", v.len(), v[0]);
    }
}
