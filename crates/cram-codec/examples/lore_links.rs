//! Typed lossless coder for lore's `links.db`, over the columnar dump that
//! `tools/lore_links/dump.py` writes (SQLite stays out of the library).
//!
//! ```text
//! cargo run --release -p cram-codec --example lore_links -- encode DUMP OUT.cram
//! cargo run --release -p cram-codec --example lore_links -- decode IN.cram DUMP
//! ```
//!
//! - node slugs: front coding, prefix lengths via `intcol`, suffixes via zstd;
//! - `src`: rows per node via `intcol`; `ord`: gap to the previous ord;
//! - `links.dst`: [`cram_codec::lossless::graph`];
//! - `links.anchor`: a 5-way kind (last anchor seen for this dst, or derived
//!   from the slug three ways, or literal), literals via zstd;
//! - `refs.text`: flag "equals the join of author, date, title, work";
//! - every other text column: lengths via `intcol`, bytes via zstd -19 with
//!   a 128 MiB window. **Text is not modelled by cram here**: that is zstd.

use cram_codec::bitio::{ByteReader, ByteWriter};
use cram_codec::lossless::arans::{Decoder, Encoder, Model};
use cram_codec::lossless::{graph, intcol};
use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"LLK1";
type Str = Option<Vec<u8>>;

fn zstd_c(x: &[u8]) -> Vec<u8> {
    let mut e = zstd::stream::Encoder::new(Vec::new(), 19).unwrap();
    e.long_distance_matching(true).unwrap();
    e.window_log(27).unwrap();
    e.write_all(x).unwrap();
    e.finish().unwrap()
}
fn zstd_d(x: &[u8]) -> Vec<u8> {
    let mut d = zstd::stream::Decoder::new(x).unwrap();
    d.window_log_max(27).unwrap();
    let mut o = Vec::new();
    d.read_to_end(&mut o).unwrap();
    o
}

fn rd_u32(p: &str) -> Vec<u32> {
    fs::read(p)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}
fn rd_i64(p: &str) -> Vec<i64> {
    fs::read(p)
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}
fn rd_str(base: &str) -> Vec<Str> {
    let dat = fs::read(format!("{base}.dat")).unwrap();
    let mut p = 0;
    rd_u32(&format!("{base}.len"))
        .into_iter()
        .map(|l| {
            (l != u32::MAX).then(|| {
                p += l as usize;
                dat[p - l as usize..p].to_vec()
            })
        })
        .collect()
}
fn wr_str(base: &str, v: &[Str]) {
    let mut lens = Vec::new();
    let mut dat = Vec::new();
    for s in v {
        match s {
            None => lens.extend_from_slice(&u32::MAX.to_le_bytes()),
            Some(b) => {
                lens.extend_from_slice(&(b.len() as u32).to_le_bytes());
                dat.extend_from_slice(b);
            }
        }
    }
    fs::write(format!("{base}.len"), lens).unwrap();
    fs::write(format!("{base}.dat"), dat).unwrap();
}

/// Text column: intcol of len+1 (0 = NULL), then zstd of the bytes.
fn enc_str(w: &mut ByteWriter, v: &[Str]) {
    let lens: Vec<u64> = v
        .iter()
        .map(|s| s.as_ref().map_or(0, |b| b.len() as u64 + 1))
        .collect();
    w.block(&intcol::encode(&lens));
    let dat: Vec<u8> = v.iter().flatten().flatten().copied().collect();
    w.block(&zstd_c(&dat));
}
fn dec_str(r: &mut ByteReader) -> Vec<Str> {
    let lens = intcol::decode(r.block().unwrap()).unwrap();
    let dat = zstd_d(r.block().unwrap());
    let mut p = 0;
    lens.into_iter()
        .map(|l| {
            (l > 0).then(|| {
                p += l as usize - 1;
                dat[p - (l as usize - 1)..p].to_vec()
            })
        })
        .collect()
}

fn cap_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}
/// Candidate anchors derived from a slug, in kind order 1..=3.
fn derived(slug: &[u8]) -> [Vec<u8>; 3] {
    let sp = String::from_utf8_lossy(slug).replace('-', " ");
    let title: Vec<String> = sp.split(' ').map(cap_first).collect();
    [
        sp.clone().into_bytes(),
        cap_first(&sp).into_bytes(),
        title.join(" ").into_bytes(),
    ]
}
/// lore's citation text rule: author, date, title, work joined by ". "
/// (just " " after a part that already ends in '.').
fn ref_join(parts: [&Str; 4]) -> Vec<u8> {
    let mut s: Vec<u8> = Vec::new();
    for p in parts.into_iter().flatten() {
        if p.is_empty() {
            continue;
        }
        if !s.is_empty() {
            s.extend_from_slice(if s.ends_with(b".") { b" " } else { b". " });
        }
        s.extend_from_slice(p);
    }
    s
}

struct Schema(Vec<(String, String, String)>);
impl Schema {
    fn tables(&self) -> Vec<String> {
        let mut t: Vec<String> = Vec::new();
        for (a, _, _) in &self.0 {
            if !t.contains(a) {
                t.push(a.clone());
            }
        }
        t
    }
    fn cols(&self, t: &str) -> Vec<(String, String)> {
        self.0
            .iter()
            .filter(|x| x.0 == t)
            .map(|x| (x.1.clone(), x.2.clone()))
            .collect()
    }
}
fn parse_schema(s: &str) -> Schema {
    Schema(
        s.lines()
            .map(|l| {
                let v: Vec<&str> = l.split_whitespace().collect();
                (v[0].into(), v[1].into(), v[2].into())
            })
            .collect(),
    )
}

/// Per-section byte account.
#[derive(Default)]
struct Account(Vec<(String, usize)>);
impl Account {
    fn add(&mut self, name: String, w: &ByteWriter, before: usize) {
        self.0.push((name, w.buf.len() - before));
    }
}

fn encode(dir: &str, out: &str) {
    let t0 = Instant::now();
    let schema_txt = fs::read_to_string(format!("{dir}/schema.txt")).unwrap();
    let create = fs::read(format!("{dir}/create.sql")).unwrap();
    let schema = parse_schema(&schema_txt);
    let nodes_raw = fs::read(format!("{dir}/nodes.txt")).unwrap();
    let nodes: Vec<&[u8]> = nodes_raw.split(|&b| b == b'\n').collect();
    let n = nodes.len();
    let mut w = ByteWriter::new();
    let mut acc = Account::default();
    w.bytes(MAGIC);
    let p = w.buf.len();
    w.block(&zstd_c(schema_txt.as_bytes()));
    w.block(&zstd_c(&create));
    acc.add("schema+ddl".into(), &w, p);
    // Front-coded node dictionary.
    let p = w.buf.len();
    let mut pre = Vec::with_capacity(n);
    let mut suf = Vec::new();
    let mut prev: &[u8] = b"";
    for s in &nodes {
        let k = prev
            .iter()
            .zip(s.iter())
            .take_while(|(a, b)| a == b)
            .count();
        pre.push(k as u64);
        suf.extend_from_slice(&s[k..]);
        suf.push(b'\n');
        prev = s;
    }
    w.varint(n as u64);
    w.block(&intcol::encode(&pre));
    w.block(&zstd_c(&suf));
    acc.add(format!("nodes ({n} slugs)"), &w, p);

    for t in schema.tables() {
        let cols = schema.cols(&t);
        let base = |c: &str| format!("{dir}/{t}.{c}");
        let mut srcs: Vec<u32> = Vec::new();
        let mut off: Vec<u64> = Vec::new();
        let mut dsts: Vec<u32> = Vec::new();
        let mut strs: HashMap<String, Vec<Str>> = HashMap::new();
        for (c, kind) in &cols {
            let p = w.buf.len();
            match kind.as_str() {
                "src" => {
                    srcs = rd_u32(&format!("{}.u32", base(c)));
                    let mut cnt = vec![0u64; n];
                    for &s in &srcs {
                        cnt[s as usize] += 1;
                    }
                    assert!(
                        srcs.windows(2).all(|p| p[0] <= p[1]),
                        "{t}: rows not in src order"
                    );
                    off.push(0);
                    for &k in &cnt {
                        off.push(off.last().unwrap() + k);
                    }
                    w.block(&intcol::encode(&cnt));
                }
                "ord" => {
                    let ord = rd_i64(&format!("{}.i64", base(c)));
                    let mut gaps = Vec::with_capacity(ord.len());
                    for i in 0..ord.len() {
                        let first = i == 0 || srcs[i] != srcs[i - 1];
                        let g = if first {
                            ord[i]
                        } else {
                            ord[i] - ord[i - 1] - 1
                        };
                        assert!(g >= 0, "{t}: ord not increasing");
                        gaps.push(g as u64);
                    }
                    w.block(&intcol::encode(&gaps));
                }
                "int" => {
                    let v = rd_i64(&format!("{}.i64", base(c)));
                    w.block(&intcol::encode(
                        &v.iter().map(|&x| x as u64).collect::<Vec<_>>(),
                    ));
                }
                "dst" => {
                    dsts = rd_u32(&format!("{}.u32", base(c)));
                    w.block(&graph::encode(&off, &dsts, graph::DEFAULT_BLOCK));
                }
                "str" => {
                    let v = rd_str(&base(c));
                    enc_str(&mut w, &v);
                    strs.insert(c.clone(), v);
                }
                _ => continue, // derived kinds go after the plain columns
            }
            acc.add(format!("{t}.{c} [{kind}]"), &w, p);
        }
        for (c, kind) in &cols {
            let p = w.buf.len();
            match kind.as_str() {
                "anchor" => {
                    let v = rd_str(&base(c));
                    let mut last: Vec<Option<Vec<u8>>> = vec![None; n];
                    let mut e = Encoder::new();
                    let mut models = vec![Model::new(5); 5];
                    let mut ctx = 0;
                    let mut lit = Vec::new();
                    for (a, &d) in v.iter().zip(&dsts) {
                        let a = a.as_ref().expect("anchor is NOT NULL");
                        let k = if last[d as usize].as_ref() == Some(a) {
                            0
                        } else {
                            derived(nodes[d as usize])
                                .iter()
                                .position(|x| x == a)
                                .map_or(4, |i| i + 1)
                        };
                        e.put(&mut models[ctx], k);
                        ctx = k;
                        if k == 4 {
                            lit.push(Some(a.clone()));
                        }
                        last[d as usize] = Some(a.clone());
                    }
                    let (r1, r2) = e.finish();
                    w.block(&r1);
                    w.block(&r2);
                    let pl = w.buf.len();
                    enc_str(&mut w, &lit);
                    acc.add(
                        format!("  of which literal anchors ({})", lit.len()),
                        &w,
                        pl,
                    );
                }
                "reftext" => {
                    let v = rd_str(&base(c));
                    let g = |k: &str| strs.get(k).unwrap();
                    let (au, da, ti, wo) = (g("author"), g("date"), g("title"), g("work"));
                    let mut e = Encoder::new();
                    let mut models = vec![Model::new(2); 2];
                    let mut ctx = 0;
                    let mut lit = Vec::new();
                    for (i, s) in v.iter().enumerate() {
                        let s = s.as_ref().expect("text is NOT NULL");
                        let k = (ref_join([&au[i], &da[i], &ti[i], &wo[i]]) != *s) as usize;
                        e.put(&mut models[ctx], k);
                        ctx = k;
                        if k == 1 {
                            lit.push(Some(s.clone()));
                        }
                    }
                    let (r1, r2) = e.finish();
                    w.block(&r1);
                    w.block(&r2);
                    enc_str(&mut w, &lit);
                }
                _ => continue,
            }
            acc.add(format!("{t}.{c} [{kind}]"), &w, p);
        }
    }
    fs::write(out, &w.buf).unwrap();
    for (k, b) in &acc.0 {
        eprintln!("{b:>12}  {k}");
    }
    eprintln!(
        "{:>12}  TOTAL  (encode {:.1}s)",
        w.buf.len(),
        t0.elapsed().as_secs_f64()
    );
}

fn decode(inp: &str, dir: &str) {
    let t0 = Instant::now();
    let buf = fs::read(inp).unwrap();
    assert_eq!(&buf[..4], MAGIC);
    let mut r = ByteReader::new(&buf[4..]);
    fs::create_dir_all(dir).unwrap();
    let schema_txt = String::from_utf8(zstd_d(r.block().unwrap())).unwrap();
    fs::write(format!("{dir}/schema.txt"), &schema_txt).unwrap();
    fs::write(format!("{dir}/create.sql"), zstd_d(r.block().unwrap())).unwrap();
    let schema = parse_schema(&schema_txt);
    let n = r.varint().unwrap() as usize;
    let pre = intcol::decode(r.block().unwrap()).unwrap();
    let suf = zstd_d(r.block().unwrap());
    let mut nodes: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut it = suf.split(|&b| b == b'\n');
    for &k in &pre {
        let mut s = nodes
            .last()
            .map_or(Vec::new(), |p: &Vec<u8>| p[..k as usize].to_vec());
        s.extend_from_slice(it.next().unwrap());
        nodes.push(s);
    }
    fs::write(format!("{dir}/nodes.txt"), nodes.join(&b'\n')).unwrap();
    for t in schema.tables() {
        let cols = schema.cols(&t);
        let base = |c: &str| format!("{dir}/{t}.{c}");
        let mut srcs: Vec<u32> = Vec::new();
        let mut off: Vec<u64> = Vec::new();
        let mut dsts: Vec<u32> = Vec::new();
        let mut strs: HashMap<String, Vec<Str>> = HashMap::new();
        for (c, kind) in &cols {
            match kind.as_str() {
                "src" => {
                    let cnt = intcol::decode(r.block().unwrap()).unwrap();
                    off.push(0);
                    for (i, &k) in cnt.iter().enumerate() {
                        off.push(off.last().unwrap() + k);
                        srcs.extend(std::iter::repeat_n(i as u32, k as usize));
                    }
                    let b: Vec<u8> = srcs.iter().flat_map(|x| x.to_le_bytes()).collect();
                    fs::write(format!("{}.u32", base(c)), b).unwrap();
                }
                "ord" => {
                    let gaps = intcol::decode(r.block().unwrap()).unwrap();
                    let mut ord = Vec::with_capacity(gaps.len());
                    for i in 0..gaps.len() {
                        let first = i == 0 || srcs[i] != srcs[i - 1];
                        let v = if first {
                            gaps[i] as i64
                        } else {
                            ord[i - 1] + 1 + gaps[i] as i64
                        };
                        ord.push(v);
                    }
                    let b: Vec<u8> = ord.iter().flat_map(|x| x.to_le_bytes()).collect();
                    fs::write(format!("{}.i64", base(c)), b).unwrap();
                }
                "int" => {
                    let v = intcol::decode(r.block().unwrap()).unwrap();
                    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    fs::write(format!("{}.i64", base(c)), b).unwrap();
                }
                "dst" => {
                    let (o2, d, _) = graph::decode(r.block().unwrap()).unwrap();
                    assert_eq!(o2, off);
                    dsts = d;
                    let b: Vec<u8> = dsts.iter().flat_map(|x| x.to_le_bytes()).collect();
                    fs::write(format!("{}.u32", base(c)), b).unwrap();
                }
                "str" => {
                    let v = dec_str(&mut r);
                    wr_str(&base(c), &v);
                    strs.insert(c.clone(), v);
                }
                _ => {}
            }
        }
        for (c, kind) in &cols {
            match kind.as_str() {
                "anchor" => {
                    let (r1, r2) = (r.block().unwrap(), r.block().unwrap());
                    let lit = dec_str(&mut r);
                    let mut li = lit.into_iter();
                    let mut d = Decoder::new(r1, r2).unwrap();
                    let mut models = vec![Model::new(5); 5];
                    let mut ctx = 0;
                    let mut last: Vec<Option<Vec<u8>>> = vec![None; n];
                    let mut out = Vec::with_capacity(dsts.len());
                    for &dst in &dsts {
                        let k = d.get(&mut models[ctx]).unwrap();
                        ctx = k;
                        let a = match k {
                            0 => last[dst as usize].clone().unwrap(),
                            1..=3 => derived(&nodes[dst as usize])[k - 1].clone(),
                            _ => li.next().unwrap().unwrap(),
                        };
                        last[dst as usize] = Some(a.clone());
                        out.push(Some(a));
                    }
                    wr_str(&base(c), &out);
                }
                "reftext" => {
                    let (r1, r2) = (r.block().unwrap(), r.block().unwrap());
                    let mut li = dec_str(&mut r).into_iter();
                    let mut d = Decoder::new(r1, r2).unwrap();
                    let mut models = vec![Model::new(2); 2];
                    let mut ctx = 0;
                    let g = |k: &str| strs.get(k).unwrap();
                    let (au, da, ti, wo) = (g("author"), g("date"), g("title"), g("work"));
                    let out: Vec<Str> = (0..au.len())
                        .map(|i| {
                            let k = d.get(&mut models[ctx]).unwrap();
                            ctx = k;
                            if k == 0 {
                                Some(ref_join([&au[i], &da[i], &ti[i], &wo[i]]))
                            } else {
                                li.next().unwrap()
                            }
                        })
                        .collect();
                    wr_str(&base(c), &out);
                }
                _ => {}
            }
        }
    }
    assert_eq!(r.position(), buf.len() - 4, "trailing bytes");
    eprintln!("decode {:.1}s", t0.elapsed().as_secs_f64());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("encode") => encode(&a[2], &a[3]),
        Some("decode") => decode(&a[2], &a[3]),
        _ => eprintln!("usage: lore_links encode DUMP OUT | decode IN DUMP"),
    }
}
