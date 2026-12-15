//! `lmzip`: lossless text compression with a tang-llm model as the predictor.
//!
//! ```text
//! lmzip encode <model-dir> <in.txt> <out.clm> [opts]
//! lmzip decode <model-dir> <in.clm> <out.txt> [opts]
//! lmzip qdump  <model-dir> <in.txt> <out.q>   [opts]   # per-position hash of the quantized logits
//! opts: --device cpu|cuda  --dtype f32|bf16|q4  --qbits N  --block TOKENS  --batch B
//!       --mode step|prefill  (encoder only: step mirrors the decoder exactly; prefill is fast)
//! ```
//!
//! Text is cut into blocks of `--block` tokens, each coded independently from a fresh cache that
//! starts at `<|endoftext|>`. The decoder runs `--batch` blocks at once, one token per block per
//! step; `--mode step` makes the encoder run the very same schedule, so on one machine the
//! logits match bit for bit. `--batch` must match between encode and decode (it is stored).

use anyhow::{anyhow, bail, Context, Result};
use cram_lm::{get_varint, lookup, put_varint, rans, span, Table};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tang_compute::ComputeDevice;
use tang_llm::model::{Dtype, Model, Segment};

const MAGIC: &[u8; 4] = b"CLM1";

#[derive(Clone)]
struct Opts {
    device: String,
    dtype: Dtype,
    qbits: u32,
    block: usize,
    batch: usize,
    prefill: bool,
    clip: u32,
}

fn parse(args: &[String]) -> Result<(Vec<String>, Opts)> {
    let mut pos = Vec::new();
    let mut o = Opts {
        device: "cpu".into(),
        dtype: Dtype::F32,
        qbits: 8,
        block: 512,
        batch: 1,
        prefill: false,
        clip: 40,
    };
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut val = || -> Result<String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| anyhow!("{a} needs a value"))
        };
        match a.as_str() {
            "--device" => o.device = val()?,
            "--dtype" => {
                o.dtype = match val()?.as_str() {
                    "f32" => Dtype::F32,
                    "bf16" => Dtype::Bf16,
                    "q4" => Dtype::Q4,
                    d => bail!("dtype {d}"),
                }
            }
            "--qbits" => o.qbits = val()?.parse()?,
            "--block" => o.block = val()?.parse()?,
            "--batch" => o.batch = val()?.parse()?,
            "--mode" => o.prefill = val()? == "prefill",
            "--clip" => o.clip = val()?.parse()?,
            _ => pos.push(a.clone()),
        }
        i += 1;
    }
    Ok((pos, o))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (pos, o) = parse(&args)?;
    if pos.len() != 4 {
        bail!("usage: lmzip encode|decode|qdump <model-dir> <in> <out> [opts]");
    }
    match o.device.as_str() {
        "cpu" => run(tang_compute::CpuDevice::new(), &pos, &o),
        #[cfg(feature = "cuda")]
        "cuda" => run(
            tang_compute::CudaComputeDevice::new().map_err(|e| anyhow!("{e}"))?,
            &pos,
            &o,
        ),
        #[cfg(feature = "metal")]
        "metal" => run(
            tang_compute::MetalDevice::new().context("no Metal device")?,
            &pos,
            &o,
        ),
        d => bail!("device {d} not built in"),
    }
}

struct Lm<D: ComputeDevice> {
    model: Model<D>,
    tok: tokenizers::Tokenizer,
    start: u32,
}

fn run<D: ComputeDevice>(dev: D, pos: &[String], o: &Opts) -> Result<()> {
    let dir = PathBuf::from(&pos[1]);
    let t0 = Instant::now();
    let model = Model::load(dev, &dir, o.block + 2, o.dtype)?;
    let tok =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    let start = tok.token_to_id("<|endoftext|>").unwrap_or(0);
    let lm = Lm { model, tok, start };
    eprintln!(
        "loaded {} in {:.1}s",
        dir.display(),
        t0.elapsed().as_secs_f64()
    );
    let (inp, out) = (Path::new(&pos[2]), Path::new(&pos[3]));
    match pos[0].as_str() {
        "encode" => encode(&lm, inp, out, o),
        "decode" => decode(&lm, inp, out),
        "qdump" => qdump(&lm, inp, out, o),
        c => bail!("command {c}"),
    }
}

fn tokenize<D: ComputeDevice>(lm: &Lm<D>, text: &str) -> Result<Vec<u32>> {
    let enc = lm.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?;
    let ids = enc.get_ids().to_vec();
    let back = lm.tok.decode(&ids, false).map_err(|e| anyhow!("{e}"))?;
    if back != text {
        bail!("tokenizer does not round-trip this text");
    }
    Ok(ids)
}

/// Visit every coded position in decoder order: groups of `batch` blocks, one token per active
/// block per step. `f(block, index_in_block, logits)` is called with the logits that predict
/// token `index_in_block`; `next(block, index)` supplies that token (encoder: known; decoder:
/// just decoded) so it can be fed on the following step.
fn schedule<D: ComputeDevice>(
    lm: &Lm<D>,
    lens: &[usize],
    batch: usize,
    mut f: impl FnMut(usize, usize, &[f32]) -> Result<u32>,
) -> Result<()> {
    let (mut fwd, mut host) = (0f64, 0f64);
    for group in (0..lens.len()).collect::<Vec<_>>().chunks(batch.max(1)) {
        let mut caches: Vec<_> = group.iter().map(|_| lm.model.new_cache()).collect();
        let mut last: Vec<u32> = vec![lm.start; group.len()];
        let longest = group.iter().map(|&b| lens[b]).max().unwrap_or(0);
        for step in 0..longest {
            let active: Vec<usize> = (0..group.len())
                .filter(|&j| step < lens[group[j]])
                .collect();
            let toks: Vec<[u32; 1]> = last.iter().map(|&t| [t]).collect();
            let logits = {
                let mut segs: Vec<Segment<'_, D::Buffer>> = caches
                    .iter_mut()
                    .enumerate()
                    .filter(|(j, _)| step < lens[group[*j]])
                    .map(|(j, c)| Segment {
                        tokens: &toks[j],
                        cache: c,
                        all: false,
                    })
                    .collect();
                let t = Instant::now();
                let r = lm.model.forward_batch(&mut segs)?;
                fwd += t.elapsed().as_secs_f64();
                r
            };
            let t = Instant::now();
            for (k, &j) in active.iter().enumerate() {
                last[j] = f(group[j], step, &logits[k])?;
            }
            host += t.elapsed().as_secs_f64();
        }
    }
    eprintln!("schedule: forward {fwd:.1}s, tables+coding {host:.1}s");
    Ok(())
}

fn encode<D: ComputeDevice>(lm: &Lm<D>, inp: &Path, out: &Path, o: &Opts) -> Result<()> {
    let text = std::fs::read_to_string(inp)?;
    let ids = tokenize(lm, &text)?;
    let blocks: Vec<&[u32]> = ids.chunks(o.block).collect();
    let lens: Vec<usize> = blocks.iter().map(|b| b.len()).collect();
    let table = Table::new(o.qbits, o.clip as f64);
    let (mut q, mut cum) = (Vec::new(), Vec::new());
    // Per block, the (start, freq) of each token in order; rANS wants them reversed.
    let mut spans: Vec<Vec<(u32, u32)>> = lens.iter().map(|&n| Vec::with_capacity(n)).collect();
    let mut ideal = 0f64;
    let t0 = Instant::now();
    let mut code = |b: usize, i: usize, logits: &[f32]| -> Result<u32> {
        table.quantize(logits, &mut q);
        table.cumulative(&q, &mut cum);
        let s = blocks[b][i];
        ideal += cram_lm::cost_bits(&cum, s as usize);
        spans[b].push(span(&cum, s as usize));
        Ok(s)
    };
    if o.prefill {
        for (b, blk) in blocks.iter().enumerate() {
            let mut cache = lm.model.new_cache();
            let mut input = vec![lm.start];
            input.extend_from_slice(&blk[..blk.len() - 1]);
            let all = lm.model.forward(&input, &mut cache, true)?;
            let v = all.len() / blk.len();
            for i in 0..blk.len() {
                code(b, i, &all[i * v..(i + 1) * v])?;
            }
        }
    } else {
        schedule(lm, &lens, o.batch, |b, i, l| code(b, i, l))?;
    }
    let secs = t0.elapsed().as_secs_f64();
    let mut hdr = MAGIC.to_vec();
    hdr.push(o.qbits as u8);
    hdr.push(o.clip as u8);
    put_varint(&mut hdr, o.batch as u64);
    put_varint(&mut hdr, blocks.len() as u64);
    let mut body = Vec::new();
    for (b, sp) in spans.iter().enumerate() {
        let mut enc = rans::Encoder::new();
        for &(st, f) in sp.iter().rev() {
            enc.put(st, f);
        }
        let bytes = enc.finish();
        put_varint(&mut hdr, lens[b] as u64);
        put_varint(&mut hdr, bytes.len() as u64);
        body.extend_from_slice(&bytes);
    }
    hdr.extend_from_slice(&body);
    std::fs::write(out, &hdr)?;
    let chars = text.chars().count() as f64;
    eprintln!(
        "encode: {} bytes, {} chars, {} tokens, {} blocks -> {} bytes ({:.4} bpc, {:.4} bpB, ideal {:.4} bpc), {:.1}s, {:.2} KB/s",
        text.len(), chars, ids.len(), blocks.len(), hdr.len(),
        hdr.len() as f64 * 8.0 / chars, hdr.len() as f64 * 8.0 / text.len() as f64,
        ideal / chars, secs, text.len() as f64 / 1024.0 / secs
    );
    Ok(())
}

fn decode<D: ComputeDevice>(lm: &Lm<D>, inp: &Path, out: &Path) -> Result<()> {
    let buf = std::fs::read(inp)?;
    if buf.get(..4) != Some(MAGIC) {
        bail!("not a CLM1 stream");
    }
    let qbits = buf[4] as u32;
    let clip = buf[5] as f64;
    let mut p = 6;
    let rd = |p: &mut usize| get_varint(&buf, p).context("truncated header");
    let batch = rd(&mut p)? as usize;
    let nb = rd(&mut p)? as usize;
    let mut lens = Vec::with_capacity(nb);
    let mut sizes = Vec::with_capacity(nb);
    for _ in 0..nb {
        lens.push(rd(&mut p)? as usize);
        sizes.push(rd(&mut p)? as usize);
    }
    let mut decs = Vec::with_capacity(nb);
    for &n in &sizes {
        decs.push(rans::Decoder::new(&buf[p..p + n]).context("short block")?);
        p += n;
    }
    let table = Table::new(qbits, clip);
    let (mut q, mut cum) = (Vec::new(), Vec::new());
    let mut ids: Vec<Vec<u32>> = lens.iter().map(|&n| Vec::with_capacity(n)).collect();
    let t0 = Instant::now();
    schedule(lm, &lens, batch, |b, _i, logits| {
        table.quantize(logits, &mut q);
        table.cumulative(&q, &mut cum);
        let d = &mut decs[b];
        let s = lookup(&cum, d.peek());
        let (st, f) = span(&cum, s);
        d.advance(st, f).context("rANS underflow")?;
        ids[b].push(s as u32);
        Ok(s as u32)
    })?;
    let secs = t0.elapsed().as_secs_f64();
    let all: Vec<u32> = ids.concat();
    let text = lm.tok.decode(&all, false).map_err(|e| anyhow!("{e}"))?;
    std::fs::write(out, &text)?;
    eprintln!(
        "decode: {} tokens -> {} bytes in {:.1}s, {:.2} KB/s",
        all.len(),
        text.len(),
        secs,
        text.len() as f64 / 1024.0 / secs
    );
    Ok(())
}

/// One line per coded position: block, index, FNV hash of the frequency table, argmax, and
/// the raw top logit's bits. Diff two dumps to see where two configurations disagree.
fn qdump<D: ComputeDevice>(lm: &Lm<D>, inp: &Path, out: &Path, o: &Opts) -> Result<()> {
    let text = std::fs::read_to_string(inp)?;
    let ids = tokenize(lm, &text)?;
    let blocks: Vec<&[u32]> = ids.chunks(o.block).collect();
    let lens: Vec<usize> = blocks.iter().map(|b| b.len()).collect();
    let table = Table::new(o.qbits, o.clip as f64);
    let (mut q, mut cum) = (Vec::new(), Vec::new());
    let mut lines = Vec::new();
    let mut line = |b: usize, i: usize, logits: &[f32]| {
        table.quantize(logits, &mut q);
        table.cumulative(&q, &mut cum);
        let mut h = 0xcbf29ce484222325u64;
        for &x in &cum {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
        let raw = logits.iter().fold(0u64, |a, &x| {
            a.wrapping_mul(31).wrapping_add(x.to_bits() as u64)
        });
        lines.push(format!("{b} {i} {h:016x} {raw:016x}"));
    };
    if o.prefill {
        for (b, blk) in blocks.iter().enumerate() {
            let mut cache = lm.model.new_cache();
            let mut input = vec![lm.start];
            input.extend_from_slice(&blk[..blk.len() - 1]);
            let all = lm.model.forward(&input, &mut cache, true)?;
            let v = all.len() / blk.len();
            for i in 0..blk.len() {
                line(b, i, &all[i * v..(i + 1) * v]);
            }
        }
    } else {
        schedule(lm, &lens, o.batch, |b, i, l| {
            line(b, i, l);
            Ok(blocks[b][i])
        })?;
    }
    lines.sort_by_key(|l| {
        let mut it = l.split(' ');
        (
            it.next().unwrap().parse::<usize>().unwrap(),
            it.next().unwrap().parse::<usize>().unwrap(),
        )
    });
    std::fs::write(out, lines.join("\n") + "\n")?;
    Ok(())
}
