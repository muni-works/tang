//! Text embeddings (Qwen3-Embedding; the text side of Qwen3-VL-Embedding): last-token pooling
//! over the final hidden states ([`crate::model::Model::embed_last`]), L2-normalised, with
//! optional Matryoshka truncation. Served as OpenAI's `POST /v1/embeddings`.
//!
//! Inputs are embedded verbatim, with the tokenizer's special tokens (Qwen3-Embedding's appends
//! `<|endoftext|>`, the token pooled). Queries want the model card's instruction prefix,
//! `Instruct: {task}\nQuery:{query}`; documents go in bare. The client adds it.

use anyhow::Result;
use std::time::SystemTime;

/// One packed forward pass of an embeddings request, for its trace: wall time (the pass ends
/// with the pooled rows' download, so it covers the GPU work), sequences, tokens, the KV
/// positions reserved for them (whole blocks a sequence), and the KV pool's work meanwhile.
#[derive(Debug, Clone, Copy)]
pub struct Pass {
    pub start: SystemTime,
    pub end: SystemTime,
    pub seqs: usize,
    pub tokens: usize,
    /// Reserved positions past `tokens`: `sum(ceil(len / BLOCK) * BLOCK) - tokens`.
    pub padded: usize,
    pub pool: crate::blocks::Counters,
    /// Requests whose inputs shared this pass (concurrent requests are merged, see
    /// [`crate::engine::Engine::embed_batch`]); `seqs`/`tokens`/`padded` are the whole pass.
    pub requests: usize,
    /// This request's own sequences in the pass.
    pub own: usize,
    /// Whether this request's trace records the pass's metrics: exactly one request of the
    /// pass does, so shared passes aren't counted once per request.
    pub metered: bool,
}

/// Where an embeddings request's time went on the worker (see [`crate::telemetry`]): timestamps
/// only, a few per pass; nothing per token.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    /// Requests merged into this one's worker turn (itself included; 0 if it never ran).
    pub merged: usize,
    pub tokenize: Option<(SystemTime, SystemTime)>,
    pub passes: Vec<Pass>,
    /// Truncation and L2 normalisation of every vector, summed (on the CPU, after each pass).
    pub finish_secs: f64,
    pub inputs: usize,
    pub tokens: usize,
}

/// Positions `len` takes in whole blocks of `block`, past `len`.
pub fn padding(lens: &[usize], block: usize) -> usize {
    lens.iter().map(|n| n.div_ceil(block) * block - n).sum()
}

/// Most KV positions one forward pass reserves: each input takes whole blocks
/// ([`crate::blocks::BLOCK`]), so 256 short inputs would hold 256 blocks. Throughput is flat
/// past a few thousand tokens a pass, so this stays small (~0.9 GB of KV for Qwen3-0.6B).
pub const PASS_TOKENS: usize = 8192;

/// Most inputs one worker turn merges from concurrent embeddings requests (the first request
/// always goes, however large). Bounds how long a merged turn holds the worker.
pub const MERGE_INPUTS: usize = 1024;

/// The pass budget: `TANG_EMBED_PASS_TOKENS` if set (at least one block), else [`PASS_TOKENS`].
/// Independent of the context window, which bounds each input, not the pass.
pub fn pass_tokens() -> usize {
    std::env::var("TANG_EMBED_PASS_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(PASS_TOKENS, |n| n.max(crate::blocks::BLOCK))
}

/// Truncate to `dims` (Matryoshka) if given, then L2-normalise.
pub fn finish(mut v: Vec<f32>, dims: Option<usize>) -> Vec<f32> {
    if let Some(d) = dims {
        v.truncate(d);
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

/// Check a request's `dimensions` against the model's width.
pub fn check_dims(dims: Option<usize>, hidden: usize) -> Result<()> {
    if let Some(d) = dims {
        anyhow::ensure!(
            d > 0 && d <= hidden,
            "dimensions must be between 1 and {hidden}"
        );
    }
    Ok(())
}

/// Split sequences (by length) into passes reserving at most `budget` positions, counting
/// each sequence in whole `block`s, in order; a sequence longer than the budget goes alone.
pub fn passes(lens: &[usize], budget: usize, block: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0, 0);
    for (i, n) in lens.iter().map(|n| n.div_ceil(block) * block).enumerate() {
        if i > start && sum + n > budget {
            out.push(start..i);
            (start, sum) = (i, 0);
        }
        sum += n;
    }
    if start < lens.len() {
        out.push(start..lens.len());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finish_normalises_and_truncates() {
        let v = finish(vec![3.0, 4.0, 12.0], None);
        let n: f32 = v.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-6);
        let t = finish(vec![3.0, 4.0, 12.0], Some(2));
        assert_eq!(t.len(), 2);
        assert!((t[0] - 0.6).abs() < 1e-6 && (t[1] - 0.8).abs() < 1e-6);
        assert_eq!(finish(vec![0.0; 3], None), vec![0.0; 3]);
    }

    #[test]
    fn dims_bounds() {
        assert!(check_dims(None, 8).is_ok());
        assert!(check_dims(Some(8), 8).is_ok());
        assert!(check_dims(Some(0), 8).is_err());
        assert!(check_dims(Some(9), 8).is_err());
    }

    #[test]
    fn padding_rounds_to_blocks() {
        // 1 -> 16 (15 pad), 16 -> 16 (0), 17 -> 32 (15)
        assert_eq!(padding(&[1, 16, 17], 16), 30);
        assert_eq!(padding(&[], 16), 0);
    }

    #[test]
    fn passes_split_by_budget() {
        assert_eq!(passes(&[3, 3, 3], 6, 1), vec![0..2, 2..3]);
        assert_eq!(passes(&[10, 1, 1], 6, 1), vec![0..1, 1..3]);
        assert_eq!(passes(&[1], 6, 1), vec![0..1]);
        assert!(passes(&[], 6, 1).is_empty());
        // Short inputs still take a whole block each.
        assert_eq!(passes(&[1; 5], 8, 4), vec![0..2, 2..4, 4..5]);
    }
}
