//! The chat stage: `LM_CHAT=<dir>` beside `LM_TOKENS` (tokens.rs), from a
//! checkpoint with `LM_INIT`.
//!
//! `<dir>` holds mu0's chat fine-tuning data (`mu0_chat_sft_v1`):
//! `manifest.json` and per bucket `<name>.u16` (token ids, episodes end to
//! end) with `<name>.idx` (`u32` length of each episode). An episode is
//! `[<|system|> … <|end|>\n] <|user|> … <|end|>\n <|assistant|> … <|end|>\n …`
//! in tok32k ids (system 31986, user 31987, assistant 31988, end 31989,
//! tool 31990, result 31991); tool calls and results sit inside assistant
//! turns.
//!
//! Loss is on the assistant's tokens only, as in mu0
//! (`train::supervised_target_mask`): a target counts from after
//! `<|assistant|>` up to and including its `<|end|>`, except a
//! `<|result|> … <|end|>` span inside it; markers that open a turn, system
//! and user text and the padding do not. The graph takes the weights as
//! its mask input (`LM_MASK=1`, set here).
//!
//! A row is a bucket drawn with the manifest's `target_token_share`, then
//! an episode of it drawn uniformly. mu0 trained on whole episodes (1024
//! tokens); ours are windows of `LM_CTX`: an episode that fits starts at
//! its first token and is padded with end-of-text, a longer one is read
//! from a uniformly drawn start, its mask still worked out on the whole
//! episode. The `raw_replay` bucket (plain text, in mu0's 40960 ids) is
//! not read: its share of the rows are windows of the `LM_TOKENS` training
//! text, every target counted.
//!
//! Held out: the last `LM_CHAT_VAL` (default 64) episodes of each bucket,
//! never drawn in training, scored whole in tiles of `LM_CTX`.
use std::cell::Cell;
use std::path::Path;

use tang_gpu::program::Runtime;
use tang_train::Rng;

use super::tokens::Tokens;
use super::{env_or, eval_windows, vocab, Cfg};

const EOT: u16 = 31984;
const SYSTEM: u16 = 31986;
const USER: u16 = 31987;
const ASSISTANT: u16 = 31988;
const END: u16 = 31989;
const RESULT: u16 = 31991;

/// mu0's `supervised_target_mask`: which tokens of an episode carry loss
/// when they are the target.
pub fn supervised(ids: &[u16]) -> Vec<bool> {
    let mut mask = vec![false; ids.len()];
    let (mut in_sup, mut in_res) = (false, false);
    for (i, &id) in ids.iter().enumerate() {
        match id {
            ASSISTANT => (in_sup, in_res) = (true, false),
            RESULT => in_res = true,
            SYSTEM | USER => (in_sup, in_res) = (false, false),
            END if in_res => in_res = false,
            END => {
                mask[i] = in_sup;
                in_sup = false;
            }
            _ => mask[i] = in_sup && !in_res,
        }
    }
    mask
}

struct Bucket {
    name: String,
    /// probability of a row
    share: f64,
    ids: Vec<u16>,
    mask: Vec<bool>,
    /// (first token, length) of each episode
    episodes: Vec<(usize, usize)>,
    /// the last `held` episodes are validation
    held: usize,
}

impl Bucket {
    /// `ctx` tokens from `start` of episode `e` with their targets and the
    /// targets' loss weights; end-of-text past the episode's end.
    fn window(&self, e: usize, start: usize, ctx: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (first, len) = self.episodes[e];
        let tok = |i: usize| if i < len { self.ids[first + i] } else { EOT } as f32;
        let w = |i: usize| (i < len && self.mask[first + i]) as u8 as f32;
        (
            (start..start + ctx).map(tok).collect(),
            (start + 1..start + ctx + 1).map(tok).collect(),
            (start + 1..start + ctx + 1).map(w).collect(),
        )
    }
}

pub struct Chat {
    buckets: Vec<Bucket>,
    /// probability that a row is plain training text
    replay: f64,
    /// (counted targets, their bytes) drawn since the last `log`
    drawn: Cell<(u64, u64)>,
}

impl Chat {
    pub fn from_env(toks: Option<&Tokens>) -> Option<Self> {
        let dir = std::env::var("LM_CHAT").ok()?;
        assert!(toks.is_some(), "LM_CHAT needs LM_TOKENS (the tokenizer and the replay text)");
        let dir = Path::new(&dir);
        let text = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(doc["format"].as_str(), Some("mu0_chat_sft_v1"));
        let hold: usize = env_or("LM_CHAT_VAL", 64);
        let (mut buckets, mut replay) = (Vec::new(), 0.0);
        for b in doc["buckets"].as_array().unwrap() {
            let name = b["name"].as_str().unwrap().to_string();
            let share = b["target_token_share"].as_f64().unwrap();
            if name == "raw_replay" {
                replay = share;
                continue;
            }
            let bytes = std::fs::read(dir.join(format!("{name}.u16"))).unwrap();
            let ids: Vec<u16> = bytes.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            assert!(ids.iter().all(|&t| (t as usize) < vocab()), "{name}: a token id outside LM_VOCAB");
            let index = std::fs::read(dir.join(format!("{name}.idx"))).unwrap();
            let mut episodes = Vec::new();
            let mut at = 0;
            for c in index.chunks(4) {
                let len = u32::from_le_bytes(c.try_into().unwrap()) as usize;
                episodes.push((at, len));
                at += len;
            }
            assert_eq!(at, ids.len(), "{name}: index and data disagree");
            let mut mask = Vec::with_capacity(ids.len());
            for &(first, len) in &episodes {
                mask.extend(supervised(&ids[first..first + len]));
            }
            let held = hold.min(episodes.len() / 10);
            buckets.push(Bucket { name, share, ids, mask, episodes, held });
        }
        let total: f64 = buckets.iter().map(|b| b.share).sum::<f64>() + replay;
        buckets.iter_mut().for_each(|b| b.share /= total);
        replay /= total;
        for b in &buckets {
            let counted = b.mask.iter().filter(|&&m| m).count();
            println!(
                "chat {}: {} episodes ({} held out), {} tokens, {:.1}% counted, {:.1}% of rows",
                b.name,
                b.episodes.len(),
                b.held,
                b.ids.len(),
                100.0 * counted as f64 / b.ids.len() as f64,
                100.0 * b.share
            );
        }
        println!("chat replay of the training text: {:.1}% of rows", 100.0 * replay);
        // the graphs take the loss weights as an input
        std::env::set_var("LM_MASK", "1");
        Some(Self { buckets, replay, drawn: Cell::new((0, 0)) })
    }

    fn count(&self, toks: &Tokens, y: &[f32], m: &[f32]) {
        let kept: Vec<f32> = y.iter().zip(m).filter(|(_, &w)| w > 0.0).map(|(&t, _)| t).collect();
        let (n, bytes) = self.drawn.get();
        self.drawn.set((n + kept.len() as u64, bytes + toks.bytes(&kept)));
    }

    /// One training row: tokens, targets, loss weights.
    pub fn window(&self, toks: &Tokens, rng: &mut Rng, ctx: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for b in &self.buckets {
            if u < b.share {
                let e = (rng.next_u64() >> 20) as usize % (b.episodes.len() - b.held);
                let len = b.episodes[e].1;
                let start = if len <= ctx { 0 } else { (rng.next_u64() >> 20) as usize % (len - ctx + 1) };
                let (x, y, m) = b.window(e, start, ctx);
                self.count(toks, &y, &m);
                return (x, y, m);
            }
            u -= b.share;
        }
        let (x, y) = toks.window(rng, ctx);
        let m = vec![1.0; ctx];
        self.count(toks, &y, &m);
        (x, y, m)
    }

    /// The training log line: `nats` is the loss summed over the counted
    /// targets drawn since the last line.
    pub fn log(&self, step: usize, nats: f64, rows: usize, ctx: usize, seconds: f64) {
        let (n, bytes) = self.drawn.replace((0, 0));
        let bits = nats / std::f64::consts::LN_2;
        println!(
            "step {step} chat_bpt {:.3} chat_bpc {:.3} counted {:.1}% elapsed {seconds:.0}s",
            bits / n as f64,
            bits / bytes as f64,
            100.0 * n as f64 / (rows * ctx) as f64
        );
    }

    /// Held-out episodes: `val_chat_bpt` / `val_chat_bpc` over the counted
    /// targets and `val_chat_<bucket>_bpt`, then the plain text columns of
    /// `Tokens::score`. `LM_EXACT=n`: the first n
    /// windows through the f64 interpreter as well (every position).
    pub fn score(&self, rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], toks: &Tokens, ctx: usize) -> Vec<(String, f64)> {
        let bits = |v: f64| v / std::f64::consts::LN_2;
        let (mut windows, mut masks, mut of) = (Vec::new(), Vec::new(), Vec::new());
        for (i, b) in self.buckets.iter().enumerate() {
            for e in b.episodes.len() - b.held..b.episodes.len() {
                for start in (0..b.episodes[e].1).step_by(ctx) {
                    let (x, y, m) = b.window(e, start, ctx);
                    windows.push((x, y));
                    masks.push(m);
                    of.push(i);
                }
            }
        }
        // the forward graph has no use for the mask input
        std::env::remove_var("LM_MASK");
        let exact: usize = env_or("LM_EXACT", 0);
        let batch = env_or("LM_EVAL_BATCH", 50usize).min(windows.len());
        let (nll, ex) = eval_windows(rt, cfg, params, &windows, cfg.passes, batch, exact);
        // the plain text it was trained on before, to see what the stage costs there
        let text = toks.score(rt, cfg, params, ctx);
        std::env::set_var("LM_MASK", "1");
        if let Some((mean, worst)) = ex {
            let n = exact.min(nll.len());
            let got: f64 = nll[..n].iter().flatten().map(|&v| v as f64).sum::<f64>() / (n * ctx) as f64;
            println!(
                "exact chat val: interpreter {:.4} bpt, cuda {:.4} bpt on the same windows (every position), worst |diff| {worst:.3e} nats",
                bits(mean),
                bits(got)
            );
        }
        // (nats, counted targets, their bytes) of a bucket's windows, or of all
        let sums = |which: Option<usize>| {
            let mut s = (0.0f64, 0u64, 0u64);
            for (w, row) in nll.iter().enumerate().filter(|(w, _)| which.is_none_or(|i| of[*w] == i)) {
                let kept: Vec<f32> = windows[w].1.iter().zip(&masks[w]).filter(|(_, &m)| m > 0.0).map(|(&t, _)| t).collect();
                s.0 += row.iter().zip(&masks[w]).map(|(&v, &m)| (v * m) as f64).sum::<f64>();
                s.1 += kept.len() as u64;
                s.2 += toks.bytes(&kept);
            }
            s
        };
        let (nats, n, bytes) = sums(None);
        println!("chat val: {} windows, {n} counted tokens, {bytes} bytes", windows.len());
        let mut out = vec![
            ("val_chat_tokens".to_string(), n as f64),
            ("val_chat_bpt".into(), bits(nats / n as f64)),
            ("val_chat_bpc".into(), bits(nats / bytes as f64)),
        ];
        for (i, b) in self.buckets.iter().enumerate() {
            let (nats, n, _) = sums(Some(i));
            out.push((format!("val_chat_{}_bpt", b.name), bits(nats / n as f64)));
        }
        out.extend(text);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_is_on_the_assistant_only() {
        // <|system|> s <|end|> <|user|> u <|end|> <|assistant|> a <|result|> r <|end|> b <|end|> <|user|> u <|end|>
        let ids = [SYSTEM, 1, END, USER, 2, END, ASSISTANT, 3, RESULT, 4, END, 5, END, USER, 6, END];
        let want = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0];
        let got: Vec<u8> = supervised(&ids).iter().map(|&m| m as u8).collect();
        assert_eq!(got, want);
    }
}
