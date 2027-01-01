//! Checkpoints inside one training run.
//!
//! `LM_SAVE_EVERY=n` with `LM_SAVE=<file>`: every n steps (and at the last
//! one) the weights go to `<file>` in the `LM_SAVE` format with the settings
//! file, and what a resume needs goes to `<file>.resume`: the step count and
//! Adam's two moments for every weight, so that file is twice the size of the
//! weights (three times the weights on disk in all). Both are written under
//! a temporary name and renamed, so a crash never leaves a half file.
//! `LM_SAVE_KEEP=1` keeps each checkpoint's weights as `<file>.step<n>`.
//!
//! `LM_RESUME=<file>`: a run with the same settings continues at the saved
//! step: the schedule at that position of the whole `LM_STEPS`, the moments
//! and Adam's step count restored, the data generator reseeded from the step
//! so it does not replay the windows already drawn.
//!
//! `LM_EVAL_EVERY=n` (token runs): the held-out loss every n steps as an
//! `eval step` line, on `LM_EVAL_TOKENS` (100000) tokens at the training
//! length.

use std::io::Write;

use tang_gpu::program::Runtime;

use super::{chat::Chat, env_or, tokens::Tokens, Cfg};

const MAGIC: &[u8; 8] = b"spinres1";

/// FNV-1a over the weights file: ties a resume file to its weights.
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

fn le(vals: &[Vec<f32>]) -> Vec<u8> {
    vals.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
}

/// Writes `<path>.tmp` and returns its name.
fn write_tmp(path: &str, parts: &[&[u8]]) -> String {
    let tmp = format!("{path}.tmp");
    let mut f = std::fs::File::create(&tmp).unwrap_or_else(|e| panic!("{tmp}: {e}"));
    for p in parts {
        f.write_all(p).unwrap();
    }
    f.sync_all().unwrap();
    tmp
}

fn write_renamed(path: &str, parts: &[&[u8]]) {
    std::fs::rename(write_tmp(path, parts), path).unwrap();
}

/// The state read back from `LM_RESUME`.
pub struct Resume {
    pub step: usize,
    /// Adam's moments, one vector per weight in `cfg.init()` order.
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl Resume {
    /// `LM_RESUME=<weights>`: the weights are read by the caller (as
    /// `LM_INIT`); this reads `<weights>.resume`. `sizes`: each weight's length.
    pub fn from_env(sizes: &[usize]) -> Option<Self> {
        let path = std::env::var("LM_RESUME").ok()?;
        let n: usize = sizes.iter().sum();
        let weights = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(weights.len(), 4 * n, "{path}: not the weights of this model");
        let side = format!("{path}.resume");
        let bytes = std::fs::read(&side).unwrap_or_else(|e| panic!("{side}: {e}"));
        assert!(bytes.len() == 32 + 8 * n && &bytes[..8] == MAGIC, "{side}: not a resume file of this model");
        let word = |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap());
        assert_eq!(word(2), hash(&weights), "{side} does not belong to {path} (a save was cut between the two files)");
        assert_eq!(word(3) as usize, n, "{side}: parameter count");
        let mut vals = bytes[32..].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()));
        let mut take = || -> Vec<Vec<f32>> { sizes.iter().map(|&s| vals.by_ref().take(s).collect()).collect() };
        let (m, v) = (take(), take());
        let step = word(1) as usize;
        println!("resume: {path} at step {step}");
        Some(Self { step, m, v })
    }
}

/// `LM_SAVE_EVERY` and `LM_EVAL_EVERY`.
pub struct Every {
    save: usize,
    path: Option<String>,
    eval: usize,
}

impl Every {
    pub fn from_env() -> Self {
        let path = std::env::var("LM_SAVE").ok();
        let save: usize = env_or("LM_SAVE_EVERY", 0);
        assert!(save == 0 || path.is_some(), "LM_SAVE_EVERY needs LM_SAVE");
        Self { save, path, eval: env_or("LM_EVAL_EVERY", 0) }
    }

    /// Is a checkpoint due after `done` of `steps` steps?
    pub fn save_due(&self, done: usize, steps: usize) -> bool {
        self.save > 0 && (done % self.save == 0 || done == steps)
    }

    /// Not at the last step: the run's own evaluation follows it.
    pub fn eval_due(&self, done: usize, steps: usize) -> bool {
        self.eval > 0 && done % self.eval == 0 && done < steps
    }

    /// Weights, settings and the resume file after `done` steps.
    pub fn save(&self, cfg: &Cfg, done: usize, p: &[Vec<f32>], m: &[Vec<f32>], v: &[Vec<f32>]) {
        let path = self.path.as_ref().unwrap();
        let weights = le(p);
        let n = (weights.len() / 4) as u64;
        let head: Vec<u8> = [done as u64, hash(&weights), n].iter().flat_map(|w| w.to_le_bytes()).collect();
        // both files are written before either is renamed, so the pair is
        // out of step only between two renames; a resume in that gap says so
        // instead of mixing two saves
        let side = format!("{path}.resume");
        let side_tmp = write_tmp(&side, &[MAGIC, &head, &le(m), &le(v)]);
        let tmp = write_tmp(path, &[&weights]);
        std::fs::rename(side_tmp, &side).unwrap();
        std::fs::rename(tmp, path).unwrap();
        // `LM_SAVE_KEEP=1`: each checkpoint's weights stay as `<file>.step<n>`
        if std::env::var("LM_SAVE_KEEP").is_ok() {
            let kept = format!("{path}.step{done}");
            let _ = std::fs::remove_file(&kept);
            std::fs::hard_link(path, &kept).unwrap();
        }
        super::ir::generate::write_settings(cfg, path, n as usize);
        println!("checkpoint: step {done} in {path}");
    }

    /// The held-out loss after `done` steps, at the training length.
    pub fn eval(&self, rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], chat: Option<&Chat>, toks: &Tokens, ctx: usize, done: usize) {
        // a short score: no interpreter check, no long windows, fewer tokens
        let keys = ["LM_EXACT", "LM_LONG_MULT", "LM_VAL_TOKENS"];
        let kept: Vec<Option<String>> = keys.iter().map(|k| std::env::var(k).ok()).collect();
        std::env::remove_var("LM_EXACT");
        std::env::set_var("LM_LONG_MULT", "1");
        std::env::set_var("LM_VAL_TOKENS", env_or("LM_EVAL_TOKENS", 100_000usize).to_string());
        let cols = match chat {
            Some(c) => c.score(rt, cfg, params, toks, ctx),
            None => toks.score(rt, cfg, params, ctx),
        };
        for (k, v) in keys.iter().zip(kept) {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
        let line: Vec<String> = cols
            .iter()
            .filter(|(k, _)| ["val_bpt", "val_bpc", "val_chat_bpt", "val_chat_bpc"].contains(&k.as_str()))
            .map(|(k, v)| format!("{k} {v:.4}"))
            .collect();
        println!("eval step {done} {}", line.join(" "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_checkpoint_reads_back() {
        let dir = std::env::temp_dir().join(format!("spin_ckpt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.bin").to_str().unwrap().to_string();
        let (p, m, v) = (vec![vec![1.0f32, 2.0], vec![3.0]], vec![vec![0.1f32, 0.2], vec![0.3]], vec![vec![4.0f32, 5.0], vec![6.0]]);
        let weights = le(&p);
        let head: Vec<u8> = [7u64, hash(&weights), 3].iter().flat_map(|w| w.to_le_bytes()).collect();
        write_renamed(&format!("{path}.resume"), &[MAGIC, &head, &le(&m), &le(&v)]);
        write_renamed(&path, &[&weights]);
        std::env::set_var("LM_RESUME", &path);
        let r = Resume::from_env(&[2, 1]).unwrap();
        std::env::remove_var("LM_RESUME");
        assert_eq!((r.step, r.m, r.v), (7, m, v));
        assert!(!std::path::Path::new(&format!("{path}.tmp")).exists());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
