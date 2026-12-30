//! Exact `u64` columns in independently decodable blocks.
//!
//! ```text
//! "CIC1"
//! varint n          values in the column
//! varint block      values per block (last may be short)
//! u8     transform  0 raw · 1 delta (zigzag, wrapping) · 2 sorted delta
//! varint len[b]     byte length of every block (the seek index)
//! block[b]          u8 alpha · block(rans) · block(raw bits)
//! ```
//!
//! Each block starts from a fresh model and from a previous value of 0, so
//! block `b` decodes from its own bytes plus the index. The model is the
//! adaptive rANS of [`super::arans`] over hybrid-uint tokens, with 8 contexts
//! keyed on the previous token. [`encode`] tries every transform that applies
//! (sorted delta only for non-decreasing columns) and keeps the smallest.

use super::arans::{alpha_for, token_ctx, Decoder, Encoder, Model};
use crate::bitio::{unzigzag, zigzag, ByteReader, ByteWriter, DecodeError};
use crate::rans::split_uint;

/// Stream magic.
pub const MAGIC: &[u8; 4] = b"CIC1";
/// Default values per block.
pub const DEFAULT_BLOCK: usize = 1 << 16;
const NCTX: usize = 8;

/// How values are turned into residuals before coding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    /// Values as they are.
    Raw = 0,
    /// `zigzag(v[i] − v[i−1])`, wrapping.
    Delta = 1,
    /// `v[i] − v[i−1]` for a non-decreasing column.
    Sorted = 2,
}

impl Transform {
    fn from_u8(t: u8) -> Result<Self, DecodeError> {
        match t {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Delta),
            2 => Ok(Self::Sorted),
            _ => Err(DecodeError::Invalid("intcol transform")),
        }
    }
}

fn residuals(vals: &[u64], t: Transform) -> Vec<u64> {
    let mut prev = 0u64;
    vals.iter()
        .map(|&v| {
            let r = match t {
                Transform::Raw => v,
                Transform::Delta => zigzag(v.wrapping_sub(prev) as i64),
                Transform::Sorted => v - prev,
            };
            prev = v;
            r
        })
        .collect()
}

/// Code a residual sequence with the 8-context token model.
pub fn encode_residuals(w: &mut ByteWriter, res: &[u64]) {
    let alpha = alpha_for(res.iter().copied());
    w.u8((alpha - 1) as u8);
    let mut models = vec![Model::new(alpha); NCTX];
    let mut e = Encoder::new();
    let mut ctx = 0;
    for &r in res {
        e.put_uint(&mut models[ctx], r);
        ctx = token_ctx(split_uint(r).0);
    }
    let (rans, raw) = e.finish();
    w.block(&rans);
    w.block(&raw);
}

/// Inverse of [`encode_residuals`] for `n` values.
pub fn decode_residuals(r: &mut ByteReader, n: usize) -> Result<Vec<u64>, DecodeError> {
    let alpha = r.u8()? as usize + 1;
    let rans = r.block()?;
    let raw = r.block()?;
    let mut d = Decoder::new(rans, raw)?;
    let mut models = vec![Model::new(alpha); NCTX];
    let mut out = Vec::with_capacity(n);
    let mut ctx = 0;
    for _ in 0..n {
        let v = d.get_uint(&mut models[ctx])?;
        ctx = token_ctx(split_uint(v).0);
        out.push(v);
    }
    if !d.at_end() {
        return Err(DecodeError::Invalid("intcol trailing rANS bytes"));
    }
    Ok(out)
}

fn encode_with(vals: &[u64], block: usize, t: Transform) -> Vec<u8> {
    let mut w = ByteWriter::new();
    w.bytes(MAGIC);
    w.varint(vals.len() as u64);
    w.varint(block as u64);
    w.u8(t as u8);
    let blocks: Vec<Vec<u8>> = vals
        .chunks(block)
        .map(|c| {
            let mut b = ByteWriter::new();
            encode_residuals(&mut b, &residuals(c, t));
            b.buf
        })
        .collect();
    for b in &blocks {
        w.varint(b.len() as u64);
    }
    for b in &blocks {
        w.bytes(b);
    }
    w.buf
}

/// Encode with blocks of `block` values, best transform.
pub fn encode_blocked(vals: &[u64], block: usize) -> Vec<u8> {
    let block = block.max(1);
    let mut ts = vec![Transform::Raw, Transform::Delta];
    if vals.windows(2).all(|p| p[0] <= p[1]) {
        ts.push(Transform::Sorted);
    }
    ts.into_iter()
        .map(|t| encode_with(vals, block, t))
        .min_by_key(|b| b.len())
        .unwrap()
}

/// Encode with [`DEFAULT_BLOCK`].
pub fn encode(vals: &[u64]) -> Vec<u8> {
    encode_blocked(vals, DEFAULT_BLOCK)
}

/// A parsed column: header plus the seek index.
#[derive(Debug)]
pub struct Column<'a> {
    /// Number of values.
    pub n: usize,
    /// Values per block.
    pub block: usize,
    /// Residual transform.
    pub transform: Transform,
    offsets: Vec<usize>,
    body: &'a [u8],
    /// Bytes the column occupied in the outer buffer.
    pub consumed: usize,
}

impl<'a> Column<'a> {
    /// Parse the header and index of a column at the start of `buf`.
    pub fn parse(buf: &'a [u8]) -> Result<Self, DecodeError> {
        let mut r = ByteReader::new(buf);
        if r.take(4)? != MAGIC {
            return Err(DecodeError::Invalid("intcol magic"));
        }
        let n = r.varint()? as usize;
        let block = r.varint()? as usize;
        if block == 0 {
            return Err(DecodeError::Invalid("intcol block"));
        }
        let transform = Transform::from_u8(r.u8()?)?;
        let nb = n.div_ceil(block);
        let mut offsets = Vec::with_capacity(nb + 1);
        offsets.push(0usize);
        for _ in 0..nb {
            let l = r.varint()? as usize;
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(l)
                    .ok_or(DecodeError::Invalid("len"))?,
            );
        }
        let start = r.position();
        let end = start + *offsets.last().unwrap();
        let body = buf.get(start..end).ok_or(DecodeError::Truncated)?;
        Ok(Self {
            n,
            block,
            transform,
            offsets,
            body,
            consumed: end,
        })
    }

    /// Number of blocks.
    pub fn blocks(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Decode block `b` alone.
    pub fn block(&self, b: usize) -> Result<Vec<u64>, DecodeError> {
        let len = self.block.min(self.n - b * self.block);
        let mut r = ByteReader::new(&self.body[self.offsets[b]..self.offsets[b + 1]]);
        let res = decode_residuals(&mut r, len)?;
        let mut prev = 0u64;
        Ok(res
            .into_iter()
            .map(|x| {
                let v = match self.transform {
                    Transform::Raw => x,
                    Transform::Delta => prev.wrapping_add(unzigzag(x) as u64),
                    Transform::Sorted => prev.wrapping_add(x),
                };
                prev = v;
                v
            })
            .collect())
    }

    /// Value at index `i` (decodes one block).
    pub fn get(&self, i: usize) -> Result<u64, DecodeError> {
        if i >= self.n {
            return Err(DecodeError::Invalid("index"));
        }
        Ok(self.block(i / self.block)?[i % self.block])
    }

    /// Every value.
    pub fn all(&self) -> Result<Vec<u64>, DecodeError> {
        let mut out = Vec::with_capacity(self.n);
        for b in 0..self.blocks() {
            out.extend(self.block(b)?);
        }
        Ok(out)
    }
}

/// Decode a whole column.
pub fn decode(buf: &[u8]) -> Result<Vec<u64>, DecodeError> {
    Column::parse(buf)?.all()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    fn cases(seed: u64) -> Vec<Vec<u64>> {
        let mut g = Lcg(seed);
        let n = (g.next() % 5000) as usize;
        let mut sorted: Vec<u64> = (0..n).map(|_| g.next() % 1_000_000).collect();
        sorted.sort();
        vec![
            vec![],
            vec![g.next()],
            (0..n).map(|_| g.next()).collect(),
            (0..n).map(|_| g.next() % 3).collect(),
            (0..n).map(|_| u64::MAX - g.next() % 4).collect(),
            (0..n as u64).map(|i| i * 3 + 1_000_000_000_000).collect(),
            (0..n)
                .map(|i| if i % 2 == 0 { 0 } else { u64::MAX })
                .collect(),
            sorted,
        ]
    }

    #[test]
    fn roundtrip_property() {
        for seed in 0..40 {
            for v in cases(seed) {
                for block in [1, 7, 256, DEFAULT_BLOCK] {
                    let buf = encode_blocked(&v, block);
                    let col = Column::parse(&buf).unwrap();
                    assert_eq!(col.consumed, buf.len(), "every byte accounted");
                    assert_eq!(col.all().unwrap(), v, "seed {seed} block {block}");
                    // Seek: any single block decodes on its own.
                    if !v.is_empty() {
                        let i = (seed as usize * 7919) % v.len();
                        assert_eq!(col.get(i).unwrap(), v[i]);
                    }
                    assert_eq!(encode_blocked(&v, block), buf, "deterministic");
                }
            }
        }
    }

    #[test]
    fn sorted_ids_are_cheap() {
        let v: Vec<u64> = (0..100_000u64).map(|i| i * 2 + (i % 3)).collect();
        let buf = encode(&v);
        assert_eq!(Column::parse(&buf).unwrap().transform, Transform::Sorted);
        assert!(buf.len() < 100_000 * 2 / 8, "{} bytes", buf.len());
    }

    #[test]
    fn corrupt_streams_fail_closed() {
        let v: Vec<u64> = (0..3000).map(|i| i * i).collect();
        let buf = encode(&v);
        for cut in [0, 3, 6, buf.len() / 2, buf.len() - 1] {
            assert!(decode(&buf[..cut]).is_err() || decode(&buf[..cut]).unwrap() != v);
        }
    }
}
