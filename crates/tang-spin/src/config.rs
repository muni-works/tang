//! A checkpoint's settings: the file `<weights>.json` next to the weights,
//! and the model configuration read from it.
//!
//! The file holds the `LM_*` variables of the `spin4_v2` example that decide
//! the graph and the layout of the weights, as strings:
//! `{"format": "spin4_v2 settings 1", "params": N, "settings": {"LM_DIM": "864", …}}`.
use std::collections::BTreeMap;

use crate::graph::SpinOpts;

/// `format` of a settings file.
pub const FORMAT: &str = "spin4_v2 settings 1";

/// A settings file's contents.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Number of weights (f32 values) in the checkpoint.
    pub params: usize,
    /// `LM_*` name to value.
    pub values: BTreeMap<String, String>,
}

/// Path of the settings file of the weights at `weights`.
pub fn settings_path(weights: &str) -> String {
    format!("{weights}.json")
}

/// The settings file of `weights`; `Ok(None)` when there is none.
pub fn read_settings(weights: &str) -> Result<Option<Settings>, String> {
    let path = settings_path(weights);
    let Ok(text) = std::fs::read_to_string(&path) else { return Ok(None) };
    let doc: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    let settings = doc["settings"].as_object().ok_or_else(|| format!("{path}: no settings"))?;
    let mut values = BTreeMap::new();
    for (key, value) in settings {
        let value = value.as_str().ok_or_else(|| format!("{path}: {key} is not a string"))?;
        values.insert(key.clone(), value.to_string());
    }
    let params = doc["params"].as_u64().unwrap_or(0) as usize;
    Ok(Some(Settings { params, values }))
}

/// Write the settings file of `weights` (`values` in the order given);
/// returns its path.
pub fn write_settings(weights: &str, params: usize, values: &[(String, String)]) -> Result<String, String> {
    let mut settings = serde_json::Map::new();
    for (key, value) in values {
        settings.insert(key.clone(), serde_json::Value::String(value.clone()));
    }
    let doc = serde_json::json!({ "format": FORMAT, "params": params, "settings": settings });
    let path = settings_path(weights);
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").map_err(|e| format!("{path}: {e}"))?;
    Ok(path)
}

/// The spin stack the step programs cover: one pass per block, single-head
/// or routed attention, recency decay, additive feed-forward.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinConfig {
    /// Width of the stream (`LM_DIM`).
    pub dim: usize,
    /// Blocks (`LM_LAYERS`).
    pub layers: usize,
    /// Fibers of `dim / fibers` coordinates each (`LM_FIBERS`).
    pub fibers: usize,
    /// Token ids are `0..vocab` (`LM_VOCAB`).
    pub vocab: usize,
    /// Householder reflections of the mixer (`LM_REFL`).
    pub reflections: usize,
    /// Newton–Schulz steps of `N⁻¹` (`LM_NS`).
    pub ns_steps: usize,
    /// Feed-forward (`LM_FF`): 0 none, 2 additive.
    pub ff: usize,
    /// Its hidden width (`LM_FF_HIDDEN`).
    pub ff_hidden: usize,
    /// Recency decay of the attention scores (`LM_DECAY`).
    pub decay: bool,
    /// Attention groups (`LM_ROUTE`; 0: every fiber attends for itself).
    pub route: usize,
    /// Positions attention reads back, the current one included: the model's
    /// window (`LM_WINDOW`), or for a model trained without one the longest
    /// text a stream is exact for (`LM_CTX` from a settings file).
    pub window: usize,
    /// RMSNorm with its own gain before the read-out (`LM_FINAL_NORM`).
    pub final_norm: bool,
    /// Positions per training window (`LM_CTX`).
    pub ctx: usize,
}

impl SpinConfig {
    /// The configuration of the checkpoint at `weights`, from its settings file.
    pub fn load(weights: &str) -> Result<Self, String> {
        let path = settings_path(weights);
        let settings = read_settings(weights)?.ok_or_else(|| format!("{path}: no settings file"))?;
        let cfg = Self::from_settings(&settings.values).map_err(|e| format!("{path}: {e}"))?;
        if settings.params != 0 && settings.params != cfg.params() {
            return Err(format!("{path}: {} weights, its settings give {}", settings.params, cfg.params()));
        }
        Ok(cfg)
    }

    /// From `LM_*` values (the example's defaults where one is absent). An
    /// error names the setting the step programs do not cover.
    pub fn from_settings(values: &BTreeMap<String, String>) -> Result<Self, String> {
        let num = |key: &str, default: usize| -> Result<usize, String> {
            match values.get(key) {
                Some(v) => v.parse().map_err(|_| format!("{key}={v}: not a number")),
                None => Ok(default),
            }
        };
        let need = |key: &str| -> Result<usize, String> {
            values.get(key).ok_or_else(|| format!("{key} missing")).and_then(|_| num(key, 0))
        };
        let model = values.get("LM_MODEL").map_or("spin", |v| v.as_str());
        if model != "spin" {
            return Err(format!("LM_MODEL={model}: not a spin model"));
        }
        // variants of the block and the stack with no step graph: (setting, its plain value)
        let plain = [
            ("LM_PASSES", 1),
            ("LM_VMAP", 0),
            ("LM_AHEADS", 1),
            ("LM_UNTIE", 0),
            ("LM_BORN", 0),
            ("LM_NOGATE", 0),
            ("LM_CONNF", 0),
            ("LM_OMAP", 0),
            ("LM_ANC", 0),
            ("LM_FMEM", 0),
            ("LM_FLAT", 0),
            ("LM_RFRAME", 0),
            ("LM_QK", 0),
            ("LM_HYBRID", 0),
            ("LM_CORE", 0),
            ("LM_LOOP", 1),
        ];
        for (key, want) in plain {
            // `LM_PASSES` is always written; the example's default for it is 2
            let default = if key == "LM_PASSES" { 2 } else { want };
            if num(key, default)? != want {
                return Err(format!("{key}={}: not covered by the step programs", num(key, default)?));
            }
        }
        if values.contains_key("LM_SETTLE_AT") {
            return Err("LM_SETTLE_AT: not covered by the step programs".into());
        }
        let ctx = need("LM_CTX")?;
        let cfg = Self {
            dim: need("LM_DIM")?,
            layers: need("LM_LAYERS")?,
            fibers: need("LM_FIBERS")?,
            vocab: need("LM_VOCAB")?,
            reflections: need("LM_REFL")?,
            ns_steps: need("LM_NS")?,
            ff: num("LM_FF", 0)?,
            ff_hidden: num("LM_FF_HIDDEN", 24)?,
            decay: num("LM_DECAY", 0)? == 1,
            route: num("LM_ROUTE", 0)?,
            window: match num("LM_WINDOW", 0)? {
                0 => ctx,
                w => w,
            },
            final_norm: values.get("LM_FINAL_NORM").is_none_or(|v| v != "0"),
            ctx,
        };
        cfg.check()?;
        Ok(cfg)
    }

    /// The sizes fit together and the feed-forward is one the step graph has.
    pub fn check(&self) -> Result<(), String> {
        let ok = |cond: bool, what: &str| if cond { Ok(()) } else { Err(what.to_string()) };
        ok(self.fibers > 0 && self.dim % self.fibers == 0, "fibers must divide dim")?;
        ok(self.dim % 2 == 0, "dim must be even")?;
        ok(self.ff == 0 || self.ff == 2, "feed-forward: 0 or 2 (additive)")?;
        ok(self.route == 0 || self.fibers % self.route == 0, "route must divide fibers")?;
        ok(self.window >= 1 && self.vocab >= 1 && self.layers >= 1, "window, vocab and layers must be positive")
    }

    /// The block options of this configuration (every other variant off).
    pub fn opts(&self) -> SpinOpts {
        SpinOpts {
            ff: self.ff,
            ff_hidden: self.ff_hidden,
            heads: 1,
            decay: self.decay,
            route: self.route,
            low: true,
            ..SpinOpts::default()
        }
    }

    /// Shapes of one block's weights, in checkpoint order: `conn_u`,
    /// `conn_v`, `precession`, `log_beta`, `log_alpha`, `catalyst_gate`,
    /// `salience`, `anchor`, mixer normals, then what the options add.
    pub fn block_shapes(&self) -> Vec<Vec<usize>> {
        let (d, f) = (self.dim, self.fibers);
        let n = d / f;
        let mut shapes: Vec<Vec<usize>> = vec![
            vec![d, d],
            vec![d, d],
            vec![f, n * n],
            vec![f],
            vec![f],
            vec![d / 2, d],
            vec![f, n],
            vec![f, n],
            vec![self.reflections, d],
        ];
        let extras = crate::graph::spin_extras(&self.opts(), d, f, 1, self.reflections);
        shapes.extend(extras.into_iter().map(|(s, _)| s));
        shapes
    }

    /// Shapes of all weights, in checkpoint order: the embedding, the
    /// blocks, the final norm's gain, the head's matrix and bias.
    pub fn shapes(&self) -> Vec<Vec<usize>> {
        let mut shapes = vec![vec![self.vocab, self.dim]];
        for _ in 0..self.layers {
            shapes.extend(self.block_shapes());
        }
        if self.final_norm {
            shapes.push(vec![self.dim]);
        }
        shapes.push(vec![self.vocab, self.dim]);
        shapes.push(vec![self.vocab]);
        shapes
    }

    /// Number of weights (f32 values) of a checkpoint.
    pub fn params(&self) -> usize {
        self.shapes().iter().map(|s| s.iter().product::<usize>()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> BTreeMap<String, String> {
        [
            ("LM_MODEL", "spin"),
            ("LM_DIM", "864"),
            ("LM_LAYERS", "12"),
            ("LM_FIBERS", "48"),
            ("LM_PASSES", "1"),
            ("LM_NS", "6"),
            ("LM_VOCAB", "256"),
            ("LM_REFL", "4"),
            ("LM_CTX", "2048"),
            ("LM_FF", "2"),
            ("LM_FF_HIDDEN", "3456"),
            ("LM_DECAY", "1"),
            ("LM_ROUTE", "8"),
            ("LM_WINDOW", "128"),
            ("LM_BANDED", "1"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
    }

    #[test]
    fn the_95m_checkpoint() {
        let cfg = SpinConfig::from_settings(&base()).unwrap();
        assert_eq!((cfg.window, cfg.ctx, cfg.final_norm), (128, 2048, true));
        // 12 blocks of 9 + 3 (feed-forward) + 2 (decay) weights, embedding, norm, head
        assert_eq!(cfg.shapes().len(), 12 * 14 + 4);
        let block: usize = cfg.block_shapes().iter().map(|s| s.iter().product::<usize>()).sum();
        assert_eq!(cfg.params(), 2 * 256 * 864 + 864 + 256 + 12 * block);
    }

    #[test]
    fn no_window_reads_the_training_length() {
        let mut v = base();
        v.remove("LM_WINDOW");
        assert_eq!(SpinConfig::from_settings(&v).unwrap().window, 2048);
    }

    #[test]
    fn other_variants_are_refused() {
        for (key, value) in [("LM_MODEL", "rope"), ("LM_PASSES", "2"), ("LM_VMAP", "1"), ("LM_FF", "3"), ("LM_SETTLE_AT", "2")] {
            let mut v = base();
            v.insert(key.to_string(), value.to_string());
            assert!(SpinConfig::from_settings(&v).is_err(), "{key}={value}");
        }
        let mut v = base();
        v.remove("LM_DIM");
        assert!(SpinConfig::from_settings(&v).is_err());
    }

    #[test]
    fn settings_file_round_trip() {
        let dir = std::env::temp_dir().join(format!("tang-spin-settings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let weights = dir.join("w.bin").to_string_lossy().to_string();
        assert_eq!(read_settings(&weights).unwrap(), None);
        let values: Vec<(String, String)> = base().into_iter().collect();
        let cfg = SpinConfig::from_settings(&base()).unwrap();
        write_settings(&weights, cfg.params(), &values).unwrap();
        let back = read_settings(&weights).unwrap().unwrap();
        assert_eq!(back.params, cfg.params());
        assert_eq!(SpinConfig::load(&weights).unwrap(), cfg);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
