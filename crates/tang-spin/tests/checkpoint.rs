//! `SPIN_CKPT=<weights file>`: its settings file gives a configuration the
//! weights fit. Skipped when the variable is not set.
use tang_spin::{SpinConfig, SpinWeights};

#[test]
fn a_checkpoint_loads_from_its_settings() {
    let Ok(path) = std::env::var("SPIN_CKPT") else {
        eprintln!("SPIN_CKPT not set: skipped");
        return;
    };
    let cfg = SpinConfig::load(&path).unwrap();
    let weights = SpinWeights::load(&path, &cfg).unwrap();
    assert_eq!(weights.tensors.len(), cfg.shapes().len());
    assert!(weights.tensors.iter().flatten().all(|v| v.is_finite()), "weights are finite");
    println!("{path}: {} weights in {} tensors, {cfg:?}", cfg.params(), weights.tensors.len());
}
