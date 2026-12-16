//! Directed multigraph adjacency, links kept in their original order.
//!
//! Nodes are re-ranked by in-degree (descending, ties by id). The in-degree
//! column is transmitted, so the decoder derives the same ranking. Each
//! link's destination is coded as its *rank* with the adaptive token model,
//! context = previous rank's token bucket within the list (0 = first link).
//! On Simple English Wikipedia this beat sorted gap coding plus a
//! permutation, and copy-list (WebGraph) references only covered 11% of links
//! with a window of 7, so neither is used.
//!
//! ```text
//! "CLG1" varint n varint block
//! intcol outdeg[n] · intcol indeg[n]
//! varint len[b] (index) · block[b] (u8 alpha, block(rans), block(raw))
//! ```
//! Blocks hold `block` consecutive source nodes and decode independently.

use super::arans::{alpha_for, token_ctx, Decoder, Encoder, Model};
use super::intcol;
use crate::bitio::{ByteReader, ByteWriter, DecodeError};
use crate::rans::split_uint;

/// Stream magic.
pub const MAGIC: &[u8; 4] = b"CLG1";
/// Default source nodes per block.
pub const DEFAULT_BLOCK: usize = 1 << 14;
const NCTX: usize = 8;

fn ranking(indeg: &[u64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..indeg.len() as u32).collect();
    order.sort_by(|&a, &b| indeg[b as usize].cmp(&indeg[a as usize]).then(a.cmp(&b)));
    order
}

/// Encode CSR adjacency: node `i`'s links are `dst[off[i]..off[i+1]]`.
pub fn encode(off: &[u64], dst: &[u32], block: usize) -> Vec<u8> {
    let n = off.len() - 1;
    let block = block.max(1);
    let mut indeg = vec![0u64; n];
    for &d in dst {
        indeg[d as usize] += 1;
    }
    let order = ranking(&indeg);
    let mut rank = vec![0u32; n];
    for (r, &v) in order.iter().enumerate() {
        rank[v as usize] = r as u32;
    }
    let outdeg: Vec<u64> = off.windows(2).map(|p| p[1] - p[0]).collect();
    let mut w = ByteWriter::new();
    w.bytes(MAGIC);
    w.varint(n as u64);
    w.varint(block as u64);
    w.bytes(&intcol::encode(&outdeg));
    w.bytes(&intcol::encode(&indeg));
    let mut blocks = Vec::new();
    for b0 in (0..n).step_by(block) {
        let b1 = (b0 + block).min(n);
        let links = &dst[off[b0] as usize..off[b1] as usize];
        let alpha = alpha_for(links.iter().map(|&d| rank[d as usize] as u64));
        let mut models = vec![Model::new(alpha); NCTX];
        let mut e = Encoder::new();
        for s in b0..b1 {
            let mut ctx = 0;
            for &d in &dst[off[s] as usize..off[s + 1] as usize] {
                let r = rank[d as usize] as u64;
                e.put_uint(&mut models[ctx], r);
                ctx = token_ctx(split_uint(r).0);
            }
        }
        let (rans, raw) = e.finish();
        let mut bw = ByteWriter::new();
        bw.u8((alpha - 1) as u8);
        bw.block(&rans);
        bw.block(&raw);
        blocks.push(bw.buf);
    }
    for b in &blocks {
        w.varint(b.len() as u64);
    }
    for b in &blocks {
        w.bytes(b);
    }
    w.buf
}

/// Inverse of [`encode`]: `(off, dst)`, plus bytes consumed.
pub fn decode(buf: &[u8]) -> Result<(Vec<u64>, Vec<u32>, usize), DecodeError> {
    let mut r = ByteReader::new(buf);
    if r.take(4)? != MAGIC {
        return Err(DecodeError::Invalid("graph magic"));
    }
    let n = r.varint()? as usize;
    let block = (r.varint()? as usize).max(1);
    let p = r.position();
    let oc = intcol::Column::parse(&buf[p..])?;
    let outdeg = oc.all()?;
    let p = p + oc.consumed;
    let ic = intcol::Column::parse(&buf[p..])?;
    let indeg = ic.all()?;
    let p = p + ic.consumed;
    if outdeg.len() != n || indeg.len() != n {
        return Err(DecodeError::Invalid("graph degree columns"));
    }
    let order = ranking(&indeg);
    let mut r = ByteReader::new(&buf[p..]);
    let nb = n.div_ceil(block);
    let lens: Vec<usize> = (0..nb)
        .map(|_| r.varint().map(|v| v as usize))
        .collect::<Result<_, _>>()?;
    let mut off = Vec::with_capacity(n + 1);
    off.push(0u64);
    for &d in &outdeg {
        off.push(off.last().unwrap() + d);
    }
    let mut dst = Vec::with_capacity(*off.last().unwrap() as usize);
    for (b, &len) in lens.iter().enumerate() {
        let mut br = ByteReader::new(r.take(len)?);
        let alpha = br.u8()? as usize + 1;
        let rans = br.block()?;
        let raw = br.block()?;
        let mut d = Decoder::new(rans, raw)?;
        let mut models = vec![Model::new(alpha); NCTX];
        for s in b * block..((b + 1) * block).min(n) {
            let mut ctx = 0;
            for _ in 0..outdeg[s] {
                let rk = d.get_uint(&mut models[ctx])?;
                ctx = token_ctx(split_uint(rk).0);
                dst.push(*order.get(rk as usize).ok_or(DecodeError::Invalid("rank"))?);
            }
        }
    }
    Ok((off, dst, p + r.position()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_property() {
        let mut s = 3u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s >> 33
        };
        for case in 0..20 {
            let n = 1 + (next() % 3000) as usize;
            let mut off = vec![0u64];
            let mut dst = Vec::new();
            for _ in 0..n {
                let k = next() % 20;
                for _ in 0..k {
                    // skewed popularity, duplicates allowed
                    let d = (next() % n as u64).min(next() % n as u64);
                    dst.push(d as u32);
                }
                off.push(dst.len() as u64);
            }
            for block in [1, 64, DEFAULT_BLOCK] {
                let buf = encode(&off, &dst, block);
                let (o2, d2, used) = decode(&buf).unwrap();
                assert_eq!(used, buf.len(), "case {case}");
                assert_eq!(o2, off);
                assert_eq!(d2, dst);
                assert_eq!(encode(&off, &dst, block), buf);
            }
        }
    }
}
