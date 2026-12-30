//! lm thread, step 4: the core as a process (the slow path of the Loon tower).
//!
//! `lm_serve <ckpt.bin>`: loads a trainer checkpoint (weights; the Adam moments
//! are skipped), compiles the batch-1 forward of the same model returning both
//! logits and final hidden state `h(x)` (`couts[0]` = logits, `couts[1]` = hidden),
//! then answers one JSON request per stdin line with JSON line(s) on stdout:
//!   {"op":"next","ids":[..],"k":8}          -> {"top":[ids],"p":[probs],"entropy":nats}
//!   {"op":"greedy","ids":[..],"n":16}       -> {"ids":[new ids]}   (argmax, stops at EOT)
//!   {"op":"score","ids":[..],"from":i}      -> {"nats":Σ -log p(ids[j] | ids[..j]) for j ≥ from}
//!   {"op":"rank","ids":[..],"cands":[..]}   -> {"p":[p(cand | ids) for each cand]}
//!   {"op":"embed","ids":[..],"pool":"mean"|"last"|"both","norm":true}
//!                                           -> {"h":[..],"dim":d,"pool":..,"norm":..}
//!   {"op":"generate","ids":[..],"max_tokens":64,"temperature":0.0,"top_k":40,
//!    "top_p":1.0,"stop_ids":[31984],"seed":1,"stream":true,"embed":false}
//!                                           -> NDJSON token events + final done event
//!   {"op":"stats"}                          -> {"calls":..,"passes":..,"ms":..}
//! Context longer than the model's window keeps the last `seq` tokens.
use std::io::{BufRead, Write};
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod ir;
use ir::{input_index, lm_forward, Arch, LmDims, LmOpts, SpinOpts, ROPE_BASE};
use tang_compile::tensor::{numel, Op, TensorId};
use tang_gpu::program::{Program, Runtime};

const EOT: usize = 31984;

/// Deterministic splitmix64 RNG for `op: "generate"` sampling.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        let mut r = Rng(seed ^ 0x9E3779B97F4A7C15);
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn parse_ids(val: &serde_json::Value, vocab: usize, field: &str) -> Result<Vec<usize>, String> {
    let arr = val.as_array().ok_or_else(|| format!("{field} must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        let id = if let Some(u) = v.as_u64() {
            u as usize
        } else if let Some(f) = v.as_f64() {
            if !f.is_finite() || f < 0.0 || f.fract() != 0.0 {
                return Err(format!("{field}[{i}] is not a non-negative integer: {v}"));
            }
            f as usize
        } else {
            return Err(format!("{field}[{i}] is not an integer: {v}"));
        };
        if id >= vocab {
            return Err(format!("{field}[{i}]={id} out of vocab range 0..{vocab}"));
        }
        out.push(id);
    }
    Ok(out)
}

fn parse_opt_bool(req: &serde_json::Value, key: &str, default: bool) -> Result<bool, String> {
    match req.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("{key} must be a boolean")),
    }
}

fn parse_opt_u64(req: &serde_json::Value, key: &str, default: u64) -> Result<u64, String> {
    match req.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| format!("{key} must be a non-negative integer")),
    }
}

fn parse_opt_f64(req: &serde_json::Value, key: &str, default: f64) -> Result<f64, String> {
    match req.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(v) => {
            let f = v.as_f64().ok_or_else(|| format!("{key} must be a number"))?;
            if !f.is_finite() {
                return Err(format!("{key} must be finite"));
            }
            Ok(f)
        }
    }
}

fn parse_pool(req: &serde_json::Value) -> Result<&'static str, String> {
    match req.get("pool") {
        None | Some(serde_json::Value::Null) => Ok("mean"),
        Some(v) => match v.as_str() {
            Some("mean") => Ok("mean"),
            Some("last") => Ok("last"),
            Some("both") => Ok("both"),
            _ => Err("pool must be \"mean\", \"last\", or \"both\"".into()),
        },
    }
}

fn softmax_checked(row: &[f32]) -> Result<(Vec<f64>, f64, f64), &'static str> {
    if !row.iter().all(|v| v.is_finite()) {
        return Err("non-finite logits");
    }
    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = row.iter().map(|&v| (v as f64 - mx).exp()).collect();
    let s: f64 = e.iter().sum();
    if !s.is_finite() || s <= 0.0 {
        return Err("non-finite softmax normalizer");
    }
    let p: Vec<f64> = e.into_iter().map(|v| v / s).collect();
    Ok((p, mx, s.ln()))
}

fn l2_normalize(v: &mut [f64]) -> Result<(), &'static str> {
    if !v.iter().all(|x| x.is_finite()) {
        return Err("non-finite hidden states");
    }
    let sq: f64 = v.iter().map(|x| x * x).sum();
    let n = sq.sqrt();
    if !n.is_finite() || n <= 1e-12 {
        return Err("zero or non-finite embedding norm");
    }
    let denom = (sq + 1e-12).sqrt();
    for x in v.iter_mut() {
        *x /= denom;
    }
    Ok(())
}

/// Pool active hidden rows (`ctx_len * d` floats, strictly `0..ctx_len`) into
/// mean/last/both embedding vectors and optionally L2-normalize.
enum PooledEmbed {
    Single(Vec<f64>),
    Both { mean: Vec<f64>, last: Vec<f64> },
}

fn pool_hidden(rows: &[f32], ctx_len: usize, d: usize, pool: &str, norm: bool) -> Result<PooledEmbed, &'static str> {
    if ctx_len == 0 || rows.len() != ctx_len * d {
        return Err("invalid hidden slice");
    }
    if !rows.iter().all(|v| v.is_finite()) {
        return Err("non-finite hidden states");
    }
    let compute_mean = || -> Vec<f64> {
        let mut h = vec![0.0f64; d];
        for p in 0..ctx_len {
            let base = p * d;
            for k in 0..d {
                h[k] += rows[base + k] as f64;
            }
        }
        let inv = 1.0 / ctx_len as f64;
        for x in &mut h {
            *x *= inv;
        }
        h
    };
    let compute_last = || -> Vec<f64> {
        let base = (ctx_len - 1) * d;
        rows[base..base + d].iter().map(|&x| x as f64).collect()
    };
    match pool {
        "mean" => {
            let mut h = compute_mean();
            if norm {
                l2_normalize(&mut h)?;
            }
            Ok(PooledEmbed::Single(h))
        }
        "last" => {
            let mut h = compute_last();
            if norm {
                l2_normalize(&mut h)?;
            }
            Ok(PooledEmbed::Single(h))
        }
        "both" => {
            let mut hm = compute_mean();
            let mut hl = compute_last();
            if norm {
                l2_normalize(&mut hm)?;
                l2_normalize(&mut hl)?;
            }
            Ok(PooledEmbed::Both { mean: hm, last: hl })
        }
        _ => Err("invalid pool mode"),
    }
}

fn sample_next(
    row: &[f32],
    temperature: f64,
    top_k: usize,
    top_p: f64,
    rng: &mut Rng,
) -> Result<(usize, f64), &'static str> {
    let (_, mx, log_z) = softmax_checked(row)?;
    let vocab = row.len();
    if temperature == 0.0 {
        let best = (0..vocab)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]).then_with(|| b.cmp(&a)))
            .unwrap();
        let logp = (row[best] as f64 - mx) - log_z;
        return Ok((best, logp));
    }
    let mut idx: Vec<usize> = (0..vocab).collect();
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
    if top_k > 0 && top_k < vocab {
        idx.truncate(top_k);
    }
    let mx_k = row[idx[0]] as f64;
    let inv_t = 1.0 / temperature;
    let mut weights: Vec<f64> = idx.iter().map(|&i| ((row[i] as f64 - mx_k) * inv_t).exp()).collect();
    let sum_w: f64 = weights.iter().sum();
    if !sum_w.is_finite() || sum_w <= 0.0 {
        return Err("non-finite sampling weights");
    }
    for w in &mut weights {
        *w /= sum_w;
    }
    let mut keep = weights.len();
    if top_p < 1.0 {
        let mut cum = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            cum += w;
            if cum >= top_p {
                keep = i + 1;
                break;
            }
        }
        keep = keep.max(1);
    }
    let kept_sum: f64 = weights[..keep].iter().sum();
    let mut u = rng.unif() * kept_sum;
    let mut pick = idx[keep - 1];
    for i in 0..keep {
        u -= weights[i];
        if u <= 0.0 {
            pick = idx[i];
            break;
        }
    }
    let logp = (row[pick] as f64 - mx) - log_z;
    Ok((pick, logp))
}

fn main() {
    let path = std::env::args().nth(1).expect("lm_serve <ckpt.bin>");
    let h: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(format!("{path}.json")).unwrap()).unwrap();
    let c = &h["cfg"];
    let u = |k: &str| c[k].as_u64().unwrap() as usize;
    let (vocab, d, layers, heads, ffh, seq) =
        (u("vocab"), u("d_model"), u("layers"), u("heads"), u("ffh"), u("seq"));
    let rope_base = c["rope_base"].as_f64().unwrap_or(ROPE_BASE);
    assert!(rope_base.is_finite() && rope_base > 0.0, "invalid rope_base in checkpoint: {rope_base}");
    let hybrid = c["hybrid"].as_u64().unwrap_or(0);
    let eot = if c["eot_mask"].as_bool().unwrap_or(false) { Some(EOT) } else { None };
    let opt = LmOpts { ffh, rope_base, hybrid, eot, ..Default::default() };

    // the trainer's arch (older checkpoints without these keys are RoPE)
    let arch = if c["arch"].as_str() == Some("spin") {
        let g = |k: &str, dflt: u64| c[k].as_u64().unwrap_or(dflt) as usize;
        Arch::Spin {
            fibers: g("fibers", 16),
            passes: g("passes", 2),
            reflections: g("refl", 4),
            ns_steps: 6,
            per_window: false,
            qk: false,
            opts: SpinOpts {
                ff: g("ff", 2),
                ff_hidden: g("ff_hidden", ffh as u64),
                heads: 1,
                decay: c["decay"].as_bool().unwrap_or(true),
                ..Default::default()
            },
        }
    } else {
        Arch::Rope
    };
    let lm = lm_forward(&LmDims { arch, vocab, d_model: d, layers, batch: 1, seq, heads, opt });
    let g = &lm.graph;
    let raw = std::fs::read(&path).unwrap();
    let mut inputs: Vec<Vec<f32>> = Vec::new();
    for node in g.nodes() {
        if let Op::Input(k) = node.op {
            if inputs.len() <= k {
                inputs.resize(k + 1, Vec::new());
            }
            inputs[k] = vec![0.0; numel(&node.shape)];
        }
    }
    let mut off = 0;
    for &p in &lm.params {
        let n = numel(g.shape(p));
        inputs[input_index(g, p)] = raw[off..off + 4 * n]
            .chunks(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        off += 4 * n;
    }
    assert_eq!(off / 4, h["n_params"].as_u64().unwrap() as usize);
    for (t, vals) in &lm.consts {
        inputs[input_index(g, *t)] = vals.iter().map(|&x| x as f32).collect();
    }
    let rt = Runtime::cuda().expect("cuda");
    let barriers: Vec<TensorId> = lm.boundaries.iter().copied().filter(|&b| b != lm.hidden).collect();
    let (cg, couts) = compile_with_barriers(g, &[lm.logits, lm.hidden], &barriers);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let prog = Program::new(&rt, cg.to_cuda_with(&couts, true), &refs);
    drop(inputs);
    let tok = prog.input(input_index(g, lm.tokens));
    eprintln!(
        "lm_serve: {} params, step {}, seq {seq}, d_model {d}, rope_base {rope_base}, eot_mask {}, ready",
        h["n_params"],
        h["step"],
        eot.is_some()
    );

    let mut calls = 0u64;
    let (passes, ms) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0f64));

    // Run one batch-1 forward pass on the last `seq` tokens of `ids`.
    // Returns `(cut, ctx_len)` where active positions are `0..ctx_len`.
    let run_ctx = |ids: &[usize]| -> Result<(usize, usize), String> {
        if ids.is_empty() {
            return Err("ids must be non-empty".into());
        }
        let t0 = Instant::now();
        let cut = ids.len().saturating_sub(seq);
        let ctx = &ids[cut..];
        let mut x = vec![0f32; seq];
        for (i, &t) in ctx.iter().enumerate() {
            x[i] = t as f32;
        }
        prog.write(&rt, tok, &x);
        prog.run(&rt);
        passes.set(passes.get() + 1);
        ms.set(ms.get() + t0.elapsed().as_secs_f64() * 1e3);
        Ok((cut, ctx.len()))
    };

    // logits rows for positions [lo, hi) of `ids` (last `seq` tokens kept)
    let forward = |ids: &[usize], lo: usize, hi: usize| -> Result<(usize, Vec<f32>), String> {
        if ids.is_empty() || lo >= hi || hi > ids.len() {
            return Err(format!("invalid forward slice [{lo}, {hi}) for len {}", ids.len()));
        }
        let cut = ids.len().saturating_sub(seq);
        if hi <= cut {
            return Err(format!(
                "requested slice [{lo}, {hi}) falls entirely before context window [{cut}, {})",
                ids.len()
            ));
        }
        let (cut, _) = run_ctx(ids)?;
        let (rlo, rhi) = (lo.max(cut) - cut, hi - cut);
        let rows = prog.read_words(&rt, couts[0], rlo * vocab..rhi * vocab);
        Ok((rlo + cut, rows))
    };

    let read_embed_current = |ctx_len: usize, pool: &str, norm: bool| -> Result<PooledEmbed, String> {
        let h_rows = prog.read_words(&rt, couts[1], 0..ctx_len * d);
        pool_hidden(&h_rows, ctx_len, d, pool, norm).map_err(String::from)
    };

    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        let req: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                writeln!(out, "{}", serde_json::json!({"error": e.to_string()})).unwrap();
                out.flush().unwrap();
                continue;
            }
        };
        calls += 1;
        let op = req["op"].as_str().unwrap_or("");
        if op == "generate" {
            let parsed = (|| -> Result<_, String> {
                let ids = parse_ids(&req["ids"], vocab, "ids")?;
                if ids.is_empty() {
                    return Err("ids must be non-empty".into());
                }
                let max_tokens = parse_opt_u64(&req, "max_tokens", 64)? as usize;
                let temperature = parse_opt_f64(&req, "temperature", 0.0)?;
                if temperature < 0.0 {
                    return Err("temperature must be >= 0.0".into());
                }
                let top_k = parse_opt_u64(&req, "top_k", 40)? as usize;
                let top_p = parse_opt_f64(&req, "top_p", 1.0)?;
                if top_p <= 0.0 || top_p > 1.0 {
                    return Err("top_p must be in (0, 1]".into());
                }
                let stop_ids = match req.get("stop_ids") {
                    None | Some(serde_json::Value::Null) => vec![EOT],
                    Some(v) => parse_ids(v, vocab, "stop_ids")?,
                };
                let seed = parse_opt_u64(&req, "seed", 1)?;
                let stream = parse_opt_bool(&req, "stream", true)?;
                let embed = parse_opt_bool(&req, "embed", false)?;
                let pool = parse_pool(&req)?;
                let norm = parse_opt_bool(&req, "norm", true)?;
                Ok((ids, max_tokens, temperature, top_k, top_p, stop_ids, seed, stream, embed, pool, norm))
            })();
            let (ids, max_tokens, temperature, top_k, top_p, stop_ids, seed, stream, embed, pool, norm) = match parsed {
                Ok(v) => v,
                Err(e) => {
                    writeln!(out, "{}", serde_json::json!({"error": e})).unwrap();
                    out.flush().unwrap();
                    continue;
                }
            };

            let t_gen = Instant::now();
            let mut rng = Rng::new(seed);
            let mut all = ids;
            let mut generated: Vec<usize> = Vec::with_capacity(max_tokens);
            let mut stop_reason = "max_tokens";
            let mut prompt_embed: Option<PooledEmbed> = None;
            let mut gen_err: Option<String> = None;

            if max_tokens == 0 && embed {
                match run_ctx(&all).and_then(|(_, ctx_len)| read_embed_current(ctx_len, pool, norm)) {
                    Ok(em) => prompt_embed = Some(em),
                    Err(e) => gen_err = Some(e),
                }
            } else {
                for pos in 0..max_tokens {
                    let (_, ctx_len) = match run_ctx(&all) {
                        Ok(v) => v,
                        Err(e) => {
                            gen_err = Some(e);
                            break;
                        }
                    };
                    if pos == 0 && embed {
                        match read_embed_current(ctx_len, pool, norm) {
                            Ok(em) => prompt_embed = Some(em),
                            Err(e) => {
                                gen_err = Some(e);
                                break;
                            }
                        }
                    }
                    let row = prog.read_words(&rt, couts[0], (ctx_len - 1) * vocab..ctx_len * vocab);
                    let (tok_id, logp) = match sample_next(&row, temperature, top_k, top_p, &mut rng) {
                        Ok(v) => v,
                        Err(e) => {
                            gen_err = Some(e.into());
                            break;
                        }
                    };
                    generated.push(tok_id);
                    all.push(tok_id);
                    if stream {
                        writeln!(
                            out,
                            "{}",
                            serde_json::json!({"event": "token", "pos": pos, "id": tok_id, "logp": logp})
                        )
                        .unwrap();
                        out.flush().unwrap();
                    }
                    if stop_ids.contains(&tok_id) {
                        stop_reason = "stop_id";
                        break;
                    }
                }
            }

            if let Some(e) = gen_err {
                let err_obj = if stream {
                    serde_json::json!({"event": "error", "error": e})
                } else {
                    serde_json::json!({"error": e})
                };
                writeln!(out, "{err_obj}").unwrap();
                out.flush().unwrap();
                continue;
            }

            let elapsed_s = t_gen.elapsed().as_secs_f64();
            let gen_ms = elapsed_s * 1e3;
            let tok_s = if elapsed_s > 0.0 { generated.len() as f64 / elapsed_s } else { 0.0 };
            let mut done = serde_json::json!({
                "event": "done",
                "ids": generated,
                "stop_reason": stop_reason,
                "tok_s": tok_s,
                "ms": gen_ms,
            });
            if let Some(em) = prompt_embed {
                let obj = done.as_object_mut().unwrap();
                match em {
                    PooledEmbed::Single(h_vec) => {
                        obj.insert("h".into(), serde_json::json!(h_vec));
                    }
                    PooledEmbed::Both { mean, last } => {
                        obj.insert("h_mean".into(), serde_json::json!(mean));
                        obj.insert("h_last".into(), serde_json::json!(last));
                    }
                }
                obj.insert("dim".into(), serde_json::json!(d));
                obj.insert("pool".into(), serde_json::json!(pool));
                obj.insert("norm".into(), serde_json::json!(norm));
            }
            writeln!(out, "{done}").unwrap();
            out.flush().unwrap();
            continue;
        }

        let reply = match op {
            "stats" => serde_json::json!({"calls": calls, "passes": passes.get(), "ms": ms.get()}),
            "embed" => {
                let res = (|| -> Result<serde_json::Value, String> {
                    let ids = parse_ids(&req["ids"], vocab, "ids")?;
                    if ids.is_empty() {
                        return Err("ids must be non-empty".into());
                    }
                    let pool = parse_pool(&req)?;
                    let norm = parse_opt_bool(&req, "norm", true)?;
                    let (_, ctx_len) = run_ctx(&ids)?;
                    match read_embed_current(ctx_len, pool, norm)? {
                        PooledEmbed::Single(h_vec) => {
                            Ok(serde_json::json!({"h": h_vec, "dim": d, "pool": pool, "norm": norm}))
                        }
                        PooledEmbed::Both { mean, last } => Ok(serde_json::json!({
                            "h_mean": mean, "h_last": last, "dim": d, "pool": "both", "norm": norm
                        })),
                    }
                })();
                match res {
                    Ok(v) => v,
                    Err(e) => serde_json::json!({"error": e}),
                }
            }
            "next" => match parse_ids(&req["ids"], vocab, "ids") {
                Err(e) => serde_json::json!({"error": e}),
                Ok(ids) if ids.is_empty() => serde_json::json!({"error": "ids must be non-empty"}),
                Ok(ids) => {
                    let k = (req["k"].as_u64().unwrap_or(8) as usize).clamp(1, vocab);
                    match forward(&ids, ids.len() - 1, ids.len()).and_then(|(_, row)| {
                        softmax_checked(&row).map_err(String::from)
                    }) {
                        Err(e) => serde_json::json!({"error": e}),
                        Ok((p, _, _)) => {
                            let mut idx: Vec<usize> = (0..vocab).collect();
                            idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
                            idx.truncate(k);
                            let ent: f64 = p.iter().filter(|&&q| q > 0.0).map(|&q| -q * q.ln()).sum();
                            serde_json::json!({"top": idx, "p": idx.iter().map(|&i| p[i]).collect::<Vec<_>>(), "entropy": ent})
                        }
                    }
                }
            },
            "greedy" => match parse_ids(&req["ids"], vocab, "ids") {
                Err(e) => serde_json::json!({"error": e}),
                Ok(ids) if ids.is_empty() => serde_json::json!({"error": "ids must be non-empty"}),
                Ok(ids) => {
                    let n = req["n"].as_u64().unwrap_or(16) as usize;
                    let mut all = ids;
                    let mut new = Vec::new();
                    let mut err: Option<String> = None;
                    for _ in 0..n {
                        match forward(&all, all.len() - 1, all.len()) {
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                            Ok((_, row)) => {
                                if !row.iter().all(|v| v.is_finite()) {
                                    err = Some("non-finite logits".into());
                                    break;
                                }
                                let best = (0..vocab)
                                    .max_by(|&a, &b| row[a].total_cmp(&row[b]).then_with(|| b.cmp(&a)))
                                    .unwrap();
                                new.push(best);
                                all.push(best);
                                if best == EOT {
                                    break;
                                }
                            }
                        }
                    }
                    match err {
                        Some(e) => serde_json::json!({"error": e}),
                        None => serde_json::json!({"ids": new}),
                    }
                }
            },
            "score" => match parse_ids(&req["ids"], vocab, "ids") {
                Err(e) => serde_json::json!({"error": e}),
                Ok(ids) if ids.len() < 2 => serde_json::json!({"error": "score requires at least 2 ids"}),
                Ok(ids) => {
                    let from = req["from"].as_u64().unwrap_or(1) as usize;
                    if from < 1 || from >= ids.len() {
                        serde_json::json!({"error": format!("from={from} out of valid range 1..{}", ids.len())})
                    } else {
                        match forward(&ids, from - 1, ids.len() - 1) {
                            Err(e) => serde_json::json!({"error": e}),
                            Ok((lo, rows)) => {
                                let mut nats = 0.0f64;
                                let mut err: Option<&'static str> = None;
                                for j in lo..ids.len() - 1 {
                                    let r = &rows[(j - lo) * vocab..(j - lo + 1) * vocab];
                                    match softmax_checked(r) {
                                        Err(e) => {
                                            err = Some(e);
                                            break;
                                        }
                                        Ok((_, mx, log_z)) => {
                                            let target = ids[j + 1];
                                            let log_p = (r[target] as f64 - mx) - log_z;
                                            nats -= log_p;
                                        }
                                    }
                                }
                                match err {
                                    Some(e) => serde_json::json!({"error": e}),
                                    None if !nats.is_finite() => serde_json::json!({"error": "non-finite nats"}),
                                    None => serde_json::json!({"nats": nats, "scored": ids.len() - 1 - lo}),
                                }
                            }
                        }
                    }
                }
            },
            "rank" => match (parse_ids(&req["ids"], vocab, "ids"), parse_ids(&req["cands"], vocab, "cands")) {
                (Err(e), _) | (_, Err(e)) => serde_json::json!({"error": e}),
                (Ok(ids), _) if ids.is_empty() => serde_json::json!({"error": "ids must be non-empty"}),
                (_, Ok(cands)) if cands.is_empty() => serde_json::json!({"error": "cands must be non-empty"}),
                (Ok(ids), Ok(cands)) => match forward(&ids, ids.len() - 1, ids.len())
                    .and_then(|(_, row)| softmax_checked(&row).map_err(String::from))
                {
                    Err(e) => serde_json::json!({"error": e}),
                    Ok((p, _, _)) => serde_json::json!({"p": cands.iter().map(|&c| p[c]).collect::<Vec<_>>()}),
                },
            },
            _ => serde_json::json!({"error": format!("bad request: op {op:?}")}),
        };
        writeln!(out, "{reply}").unwrap();
        out.flush().unwrap();
    }
}
