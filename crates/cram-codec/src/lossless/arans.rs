//! Adaptive multi-symbol rANS.
//!
//! The static coder in [`crate::rans`] transmits one frequency table per
//! block. This one transmits none: encoder and decoder run the same
//! count-based model forward, rebuilding a `2^14`-total table from the counts
//! every `period` symbols (16, doubling to 1024). Because rANS is LIFO, the
//! encoder records each symbol's `(start, freq)` during the forward pass and
//! codes them in reverse at [`Encoder::finish`]. Everything is integer
//! arithmetic and the rebuild is a fixed function of the counts, so streams
//! are bit-exact across platforms.
//!
//! Integers use the hybrid-uint split of [`crate::rans::split_uint`]: the
//! token is modelled, the bits below it go raw to a side bit stream.

use crate::bitio::{BitReader, BitWriter, DecodeError};
use crate::rans::{split_uint, token_base};

const SCALE_BITS: u32 = 14;
const M: u32 = 1 << SCALE_BITS;
const RANS_L: u32 = 1 << 23;
/// Largest alphabet a model may have (tokens of any `u64` fit).
pub const MAX_ALPHA: usize = 256;
const INC: u32 = 24;
const LIMIT: u32 = 1 << 16;
const MAX_PERIOD: u32 = 1024;

/// Adaptive frequency model over `alpha` symbols.
#[derive(Clone, Debug)]
pub struct Model {
    counts: Vec<u32>,
    total: u32,
    freq: Vec<u32>,
    start: Vec<u32>,
    lut: Vec<u8>,
    pending: u32,
    period: u32,
}

impl Model {
    /// Fresh model, every symbol equally likely.
    pub fn new(alpha: usize) -> Self {
        assert!((1..=MAX_ALPHA).contains(&alpha), "alphabet size");
        let mut m = Self {
            counts: vec![1; alpha],
            total: alpha as u32,
            freq: vec![0; alpha],
            start: vec![0; alpha],
            lut: vec![0; M as usize],
            pending: 0,
            period: 16,
        };
        m.rebuild();
        m
    }

    /// Alphabet size.
    pub fn alpha(&self) -> usize {
        self.counts.len()
    }

    fn rebuild(&mut self) {
        let total = self.total as u64;
        let mut sum = 0i64;
        let mut arg = 0usize;
        for (i, (&c, f)) in self.counts.iter().zip(self.freq.iter_mut()).enumerate() {
            *f = ((c as u64 * M as u64 / total) as u32).max(1);
            sum += *f as i64;
            if c > self.counts[arg] {
                arg = i;
            }
        }
        let mut diff = M as i64 - sum;
        if diff > 0 {
            self.freq[arg] += diff as u32;
        }
        while diff < 0 {
            // Take from the largest bins, deterministic tie order (low index).
            let mut best = 0usize;
            for i in 1..self.freq.len() {
                if self.freq[i] > self.freq[best] {
                    best = i;
                }
            }
            let take = ((self.freq[best] - 1) as i64).min(-diff);
            self.freq[best] -= take as u32;
            diff += take;
        }
        let mut acc = 0u32;
        for (s, (&f, st)) in self.freq.iter().zip(self.start.iter_mut()).enumerate() {
            *st = acc;
            self.lut[acc as usize..(acc + f) as usize].fill(s as u8);
            acc += f;
        }
    }

    #[inline]
    fn update(&mut self, s: usize) {
        self.counts[s] += INC;
        self.total += INC;
        if self.total > LIMIT {
            self.total = 0;
            for c in &mut self.counts {
                *c = (*c + 1) >> 1;
                self.total += *c;
            }
        }
        self.pending += 1;
        if self.pending >= self.period {
            self.pending = 0;
            self.period = (self.period * 2).min(MAX_PERIOD);
            self.rebuild();
        }
    }

    /// Ideal cost of `s` under the current table, in bits.
    pub fn cost(&self, s: usize) -> f64 {
        (M as f64 / self.freq[s] as f64).log2()
    }
}

/// Token alphabet needed for every value of `vals` (at least 1).
pub fn alpha_for(vals: impl IntoIterator<Item = u64>) -> usize {
    vals.into_iter()
        .map(|u| split_uint(u).0 as usize + 1)
        .max()
        .unwrap_or(1)
}

/// Forward-pass recorder; [`Encoder::finish`] produces the streams.
#[derive(Default, Debug)]
pub struct Encoder {
    ops: Vec<(u32, u32)>,
    bits: BitWriter,
}

impl Encoder {
    /// Empty encoder.
    pub fn new() -> Self {
        Self::default()
    }
    /// Code symbol `s` (< `m.alpha()`), then adapt `m`.
    #[inline]
    pub fn put(&mut self, m: &mut Model, s: usize) {
        self.ops.push((m.start[s], m.freq[s]));
        m.update(s);
    }
    /// Code `u` as a hybrid-uint token under `m` plus raw low bits.
    #[inline]
    pub fn put_uint(&mut self, m: &mut Model, u: u64) {
        let (t, e, n) = split_uint(u);
        self.put(m, t as usize);
        self.raw(e, n);
    }
    /// Append `n` (≤ 64) raw bits.
    #[inline]
    pub fn raw(&mut self, v: u64, n: u32) {
        if n > 32 {
            self.bits.put(v & 0xffff_ffff, 32);
            self.bits.put(v >> 32, n - 32);
        } else {
            self.bits.put(v, n);
        }
    }
    /// `(rans bytes, raw bits)`.
    pub fn finish(self) -> (Vec<u8>, Vec<u8>) {
        let mut out = Vec::with_capacity(self.ops.len() / 2 + 8);
        let mut x: u32 = RANS_L;
        for &(start, f) in self.ops.iter().rev() {
            let x_max = ((RANS_L >> SCALE_BITS) << 8) * f;
            while x >= x_max {
                out.push(x as u8);
                x >>= 8;
            }
            x = ((x / f) << SCALE_BITS) + (x % f) + start;
        }
        out.extend_from_slice(&x.to_le_bytes());
        out.reverse();
        (out, self.bits.finish())
    }
}

/// Decoder over the two streams [`Encoder::finish`] returned.
#[derive(Debug)]
pub struct Decoder<'a> {
    x: u32,
    rans: &'a [u8],
    pos: usize,
    bits: BitReader<'a>,
}

impl<'a> Decoder<'a> {
    /// Start decoding.
    pub fn new(rans: &'a [u8], raw: &'a [u8]) -> Result<Self, DecodeError> {
        let head = rans.get(..4).ok_or(DecodeError::Truncated)?;
        Ok(Self {
            x: u32::from_be_bytes(head.try_into().unwrap()),
            rans,
            pos: 4,
            bits: BitReader::new(raw),
        })
    }
    /// Next symbol under `m`, then adapt `m`.
    #[inline]
    pub fn get(&mut self, m: &mut Model) -> Result<usize, DecodeError> {
        let slot = self.x & (M - 1);
        let s = m.lut[slot as usize] as usize;
        self.x = m.freq[s] * (self.x >> SCALE_BITS) + slot - m.start[s];
        while self.x < RANS_L {
            let b = *self.rans.get(self.pos).ok_or(DecodeError::Truncated)?;
            self.pos += 1;
            self.x = (self.x << 8) | b as u32;
        }
        m.update(s);
        Ok(s)
    }
    /// Next hybrid-uint value.
    #[inline]
    pub fn get_uint(&mut self, m: &mut Model) -> Result<u64, DecodeError> {
        let t = self.get(m)? as u32;
        let (base, n) = token_base(t);
        Ok(base.wrapping_add(self.raw(n)?))
    }
    /// `n` (≤ 64) raw bits.
    #[inline]
    pub fn raw(&mut self, n: u32) -> Result<u64, DecodeError> {
        if n > 32 {
            let lo = self.bits.get(32)?;
            Ok(lo | self.bits.get(n - 32)? << 32)
        } else {
            self.bits.get(n)
        }
    }
    /// True once the decoder has consumed every rANS byte (a well-formed
    /// stream ends exactly there).
    pub fn at_end(&self) -> bool {
        self.pos == self.rans.len() && self.x == RANS_L
    }
}

/// Context bucket for "the previous token was `t`" (0 is reserved for
/// "no previous value"), 8 buckets in all.
#[inline]
pub fn token_ctx(t: u32) -> usize {
    match t {
        0 => 1,
        1 => 2,
        2..=3 => 3,
        4..=7 => 4,
        8..=15 => 5,
        16..=31 => 6,
        _ => 7,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_roundtrip() {
        let mut seed = 1u64;
        let syms: Vec<usize> = (0..50_000)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let r = (seed >> 33) % 100;
                if r < 70 {
                    0
                } else if r < 90 {
                    1
                } else {
                    (r % 7) as usize
                }
            })
            .collect();
        let mut e = Encoder::new();
        let mut m = Model::new(7);
        for &s in &syms {
            e.put(&mut m, s);
        }
        let (rans, raw) = e.finish();
        // Skewed source: well under 3 bits/symbol.
        assert!(rans.len() * 8 < syms.len() * 2);
        let mut d = Decoder::new(&rans, &raw).unwrap();
        let mut m = Model::new(7);
        for &s in &syms {
            assert_eq!(d.get(&mut m).unwrap(), s);
        }
        assert!(d.at_end());
    }

    #[test]
    fn uints_roundtrip_full_range() {
        let vals: Vec<u64> = (0..2000u64)
            .map(|i| i.wrapping_mul(0x9E3779B97F4A7C15) >> (i % 64))
            .chain([0, 1, u64::MAX, u64::MAX - 1, 1 << 63])
            .collect();
        let alpha = alpha_for(vals.iter().copied());
        let mut e = Encoder::new();
        let mut m = Model::new(alpha);
        for &v in &vals {
            e.put_uint(&mut m, v);
        }
        let (rans, raw) = e.finish();
        let mut d = Decoder::new(&rans, &raw).unwrap();
        let mut m = Model::new(alpha);
        for &v in &vals {
            assert_eq!(d.get_uint(&mut m).unwrap(), v);
        }
    }
}
