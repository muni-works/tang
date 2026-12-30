//! Compile passes that make the training step faster without changing what it
//! computes. All are switched by environment variables and off by default:
//!
//! - `PZ_SPLIT=P`: a long sum with few outputs (a weight gradient: 96 x 96
//!   outputs, each a sum over batch x cells) becomes `P` partial sums over
//!   slices of the batch plus one short sum. The tiled kernel then has `P`
//!   times the thread groups; without it a 96 x 96 output is 4 groups on a card
//!   with 82 processors. Only the order of the additions changes.
//! - `PZ_SHORT=1`: a sum of at most 32 terms with at least 1024 outputs runs on
//!   one thread per output. The compiler's rule gives every output a block of
//!   256 threads whatever the length of its sum, so a 16-term sum leaves 240
//!   of them idle.
use tang_compile::tensor::{numel, TensorGraph, TensorId};

fn env(key: &str) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// `tang_bench::ir_model::compile_with_barriers` with the passes above.
pub fn compile_passes(g: &TensorGraph, outputs: &[TensorId], barriers: &[TensorId]) -> (TensorGraph, Vec<TensorId>) {
    let split = env("PZ_SPLIT");
    let short = env("PZ_SHORT") == 1;
    if split < 2 && !short {
        return tang_bench::ir_model::compile_with_barriers(g, outputs, barriers);
    }
    let all: Vec<TensorId> = outputs.iter().chain(barriers).copied().collect();
    let (g, outs) = g.stabilize_softmax(&all);
    let (g, outs) = g.substitute_maps(&outs);
    let (g, outs) = g.eliminate_common(&outs);
    let (g, outs) = g.merge_siblings(&outs);
    let (g, outs) = g.relayout(&outs);
    let (g, outs) = g.merge_reduce_dims(&outs);
    let (g, outs) = g.split_reduce_dims(&outs);
    let (mut g, mut outs) = if split >= 2 { split_long_sums(g, outs, split) } else { (g, outs) };
    g.schedule_auto(&outs);
    if short {
        let ids: Vec<TensorId> = (0..g.nodes().len()).map(TensorId::from_index).collect();
        for t in ids {
            let small = g.nodes()[t.index()].split > 0
                && g.tiled_reduction(t.index())
                    .and_then(|r| g.comp_at(r))
                    .is_some_and(|c| numel(&c.red) <= 32 && numel(&c.out) >= 1024);
            if small {
                g.set_schedule(t, 0, (0, 0, 0), (1, 1));
            }
        }
    }
    outs.truncate(outputs.len());
    (g, outs)
}

/// Long sums (at least 1024 terms) with at most 64 Ki outputs, cut into `parts`.
fn split_long_sums(mut g: TensorGraph, mut outs: Vec<TensorId>, parts: usize) -> (TensorGraph, Vec<TensorId>) {
    let mut done = 0;
    let min = match env("PZ_SPLIT_MIN") {
        0 => 1024,
        n => n,
    };
    // node numbers move after every rewrite: find the next candidate afresh
    loop {
        let next = g.nodes().iter().enumerate().find_map(|(i, _)| {
            let c = g.comp_at(i)?;
            let first = c.red.first()?.n();
            // a cut sum has `parts` terms or 1/parts of them: never picked twice
            let long = numel(&c.red) >= min.max(numel(&c.red) / parts + 1);
            (long && !c.has_gather() && c.tuple <= 1 && first % parts == 0 && numel(&c.out) <= 1 << 16)
                .then(|| TensorId::from_index(i))
        });
        let Some(t) = next else { break };
        match g.split_reduction(&outs, t, parts) {
            Ok((g2, o2)) => (g, outs) = (g2, o2),
            Err(e) => panic!("split_long_sums: {e}"),
        }
        done += 1;
        assert!(done < 10_000, "split_long_sums does not terminate");
    }
    println!("split: {done} long sums cut into {parts} parts");
    (g, outs)
}
