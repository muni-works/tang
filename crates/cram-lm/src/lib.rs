//! Lossless text compression with a language model as the predictor.
//!
//! A causal LM (run by `tang-llm`) gives a distribution over the next token; that distribution
//! is turned into an **integer** frequency table and the token is coded with an adaptive rANS
//! coder under it. The decoder runs the same model, rebuilds the same table, and reads the token
//! back. Everything after the logits is integer arithmetic, so the only thing that has to match
//! between encoder and decoder is the model's logits after [`quantize`].
//!
//! cram-codec's own `rans` module codes blocks under a *transmitted static* table at 14-bit
//! precision; an LM needs a fresh table per symbol over a ~150k-token vocabulary, which needs
//! more precision than 14 bits gives (every token must keep a slot). So this crate carries a
//! 64-bit-state / 32-bit-renormalised rANS (Giesen's `rans64`) with 24-bit tables: the same
//! construction as cram's `rans_byte`, wider.
//!
//! ## Determinism
//! The frequency table is a pure function of the quantized logits:
//! `q_i = round(logit_i * 2^qbits)` (an f32 → i32 rounding, exact on every IEEE machine), the
//! weight of token `i` is a fixed-point `exp(-(max q − q_i) / 2^qbits)` from a table built with
//! only `+ − × ÷` on f64 (correctly rounded, so identical everywhere: no libm), and frequencies
//! come from u64 integer division. Two machines agree on the stream iff they agree on every
//! `q_i`. Quantizing coarser makes that likelier but never certain: a logit sitting on a
//! rounding boundary flips with any last-bit difference. See the crate README for measurements.

pub mod rans;

/// Total of every frequency table, in bits.
pub const SCALE_BITS: u32 = 24;
const TOTAL: u64 = 1 << SCALE_BITS;
/// Fixed-point scale of the weights.
const W_ONE: f64 = (1u64 << 32) as f64;

/// `exp(-x)` for `x ≥ 0` from `+ − × ÷` only (no libm), so identical on every IEEE-754 machine.
fn exp_neg(x: f64) -> f64 {
    // exp(-x) = exp(-x / 2^k)^(2^k), with the reduced argument in [0, 1/64).
    let mut k = 0u32;
    let mut r = x;
    while r >= 1.0 / 64.0 {
        r *= 0.5;
        k += 1;
    }
    // Taylor series of exp(-r): 12 terms is far below f64 precision for r < 1/64.
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    for n in 1..14 {
        term = term * (-r) / n as f64;
        sum += term;
    }
    for _ in 0..k {
        sum *= sum;
    }
    sum
}

/// Logits → integer frequency tables, for one quantization step.
pub struct Table {
    qbits: u32,
    /// Weight for a quantized gap `d = max − q`, `d < weights.len()`; gaps past the end get 0
    /// (the token still keeps frequency 1).
    weights: Vec<u64>,
}

impl Table {
    /// Logits are quantized to multiples of `2^-qbits` nats; gaps beyond `clip` nats below the
    /// top logit all weigh the same (zero, before the floor of 1).
    pub fn new(qbits: u32, clip: f64) -> Self {
        let n = (clip * (1u64 << qbits) as f64) as usize + 1;
        let step = 1.0 / (1u64 << qbits) as f64;
        let weights = (0..n)
            .map(|d| (exp_neg(d as f64 * step) * W_ONE) as u64)
            .collect();
        Self { qbits, weights }
    }

    pub fn qbits(&self) -> u32 {
        self.qbits
    }

    /// Quantize a row of logits (the only float step that the two sides must agree on).
    pub fn quantize(&self, logits: &[f32], out: &mut Vec<i32>) {
        let s = (1u64 << self.qbits) as f32;
        out.clear();
        // f32 multiply by a power of two is exact; round-to-nearest-even of a finite f32 to
        // i32 is exact. So `q` is a deterministic function of the f32 logits' bits.
        out.extend(logits.iter().map(|&l| (l * s).round_ties_even() as i32));
    }

    /// Cumulative frequency table (length `V + 1`, `cum[V] == 2^SCALE_BITS`) for quantized
    /// logits `q`. Every token gets at least 1; the remainder goes to the first top token.
    pub fn cumulative(&self, q: &[i32], cum: &mut Vec<u32>) {
        let v = q.len() as u64;
        let max = *q.iter().max().expect("empty vocabulary");
        let wlen = self.weights.len();
        let mut wsum: u64 = 0;
        let mut top = 0usize;
        for (i, &x) in q.iter().enumerate() {
            let d = (max - x) as usize;
            if d == 0 && wsum == 0 {
                top = i;
            }
            if d < wlen {
                wsum += self.weights[d];
            }
        }
        let spare = TOTAL - v;
        // w < 2^32 and spare < 2^24, so w * spare fits in u64; wsum >= 2^32 (the top token).
        cum.clear();
        cum.reserve(q.len() + 1);
        let mut acc = 0u64;
        let mut used = 0u64;
        for &x in q {
            cum.push(acc as u32);
            let d = (max - x) as usize;
            let w = if d < wlen { self.weights[d] } else { 0 };
            let f = 1 + w * spare / wsum;
            acc += f;
            used += f;
        }
        cum.push(acc as u32);
        // Floors leave a remainder < V: give it to the top token, shifting everything after.
        let rem = (TOTAL - used) as u32;
        for c in cum.iter_mut().skip(top + 1) {
            *c += rem;
        }
        debug_assert_eq!(*cum.last().unwrap() as u64, TOTAL);
    }
}

/// `start, freq` of symbol `s` in a cumulative table.
#[inline]
pub fn span(cum: &[u32], s: usize) -> (u32, u32) {
    (cum[s], cum[s + 1] - cum[s])
}

/// The symbol whose span holds `slot`.
#[inline]
pub fn lookup(cum: &[u32], slot: u32) -> usize {
    // Last index with cum[i] <= slot.
    cum.partition_point(|&c| c <= slot) - 1
}

/// Bits the coder will spend on symbol `s` (for reporting).
pub fn cost_bits(cum: &[u32], s: usize) -> f64 {
    let (_, f) = span(cum, s);
    SCALE_BITS as f64 - (f as f64).log2()
}

pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn get_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = *buf.get(*pos)?;
        *pos += 1;
        v |= ((b & 0x7f) as u64) << shift;
        if b < 0x80 {
            return Some(v);
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_libm() {
        for i in 0..2000 {
            let x = i as f64 * 0.0173;
            let a = exp_neg(x);
            let b = (-x).exp();
            assert!((a - b).abs() <= 1e-11 * b + 1e-300, "{x}: {a} vs {b}");
        }
    }

    #[test]
    fn table_sums_and_roundtrips() {
        let t = Table::new(4, 40.0);
        let logits: Vec<f32> = (0..50_000)
            .map(|i| ((i * 7919) % 1000) as f32 * 0.03 - 12.0)
            .collect();
        let mut q = Vec::new();
        let mut cum = Vec::new();
        t.quantize(&logits, &mut q);
        t.cumulative(&q, &mut cum);
        assert_eq!(*cum.last().unwrap() as u64, TOTAL);
        let syms: Vec<usize> = (0..5000).map(|i| (i * 104729) % 50_000).collect();
        let mut enc = rans::Encoder::new();
        for &s in syms.iter().rev() {
            let (st, f) = span(&cum, s);
            enc.put(st, f);
        }
        let bytes = enc.finish();
        let mut dec = rans::Decoder::new(&bytes).unwrap();
        for &s in &syms {
            let slot = dec.peek();
            let got = lookup(&cum, slot);
            assert_eq!(got, s);
            let (st, f) = span(&cum, got);
            dec.advance(st, f).unwrap();
        }
    }
}
