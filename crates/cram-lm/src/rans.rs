//! 64-bit-state rANS with 32-bit renormalisation (Giesen's `rans64`), adaptive: every symbol
//! brings its own `(start, freq)` out of a `2^SCALE_BITS` total. Integer only.
//!
//! The encoder works backwards (LIFO), so callers push symbols in reverse order; it buffers
//! nothing but the output words.

use crate::SCALE_BITS;

const L: u64 = 1 << 31;

pub struct Encoder {
    x: u64,
    /// Output words, in the order they were emitted (reversed on finish).
    words: Vec<u32>,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            x: L,
            words: Vec::new(),
        }
    }

    /// Encode one symbol. Call in **reverse** symbol order.
    #[inline]
    pub fn put(&mut self, start: u32, freq: u32) {
        debug_assert!(freq > 0);
        let x_max = ((L >> SCALE_BITS) << 32) * freq as u64;
        if self.x >= x_max {
            self.words.push(self.x as u32);
            self.x >>= 32;
        }
        self.x = ((self.x / freq as u64) << SCALE_BITS) + (self.x % freq as u64) + start as u64;
    }

    /// Final state then the words, little-endian, in decode order.
    pub fn finish(mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + 4 * self.words.len());
        out.extend_from_slice(&self.x.to_le_bytes());
        self.words.reverse();
        for w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

pub struct Decoder<'a> {
    x: u64,
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Decoder<'a> {
    pub fn new(buf: &'a [u8]) -> Option<Self> {
        let x = u64::from_le_bytes(buf.get(..8)?.try_into().ok()?);
        Some(Self { x, buf, pos: 8 })
    }

    /// The slot of the next symbol, in `0..2^SCALE_BITS`.
    #[inline]
    pub fn peek(&self) -> u32 {
        (self.x & ((1u64 << SCALE_BITS) - 1)) as u32
    }

    /// Consume the symbol at `peek()`, whose span is `(start, freq)`.
    #[inline]
    pub fn advance(&mut self, start: u32, freq: u32) -> Option<()> {
        let mask = (1u64 << SCALE_BITS) - 1;
        self.x = freq as u64 * (self.x >> SCALE_BITS) + (self.x & mask) - start as u64;
        if self.x < L {
            let w = u32::from_le_bytes(self.buf.get(self.pos..self.pos + 4)?.try_into().ok()?);
            self.pos += 4;
            self.x = (self.x << 32) | w as u64;
        }
        Some(())
    }
}
