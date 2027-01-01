//! A `SpinServer` on random weights against the single-lane step program:
//! two streams stepped from two threads, one dropped, a third opened into
//! its lane, and one more stream than lanes. CUDA only: skipped without a
//! device.
#![cfg(feature = "cuda")]

use tang_gpu::program::Runtime;
use tang_spin::{host_pick, uniform, Draw, Lanes, Next, ServeOpts, SpinConfig, SpinServer, SpinWeights, StepOpts, Want, Weights};

fn config() -> SpinConfig {
    SpinConfig {
        dim: 64,
        layers: 2,
        fibers: 8,
        vocab: 256,
        reflections: 4,
        ns_steps: 6,
        ff: 2,
        ff_hidden: 96,
        decay: true,
        route: 4,
        window: 12,
        final_norm: true,
        ctx: 64,
    }
}

/// Uniform values in ±0.2 per tensor.
fn tensors(cfg: &SpinConfig) -> Vec<Vec<f32>> {
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
    };
    cfg.shapes().iter().map(|s| (0..s.iter().product::<usize>()).map(|_| next()).collect()).collect()
}

fn text(seed: usize, len: usize) -> Vec<usize> {
    (0..len).map(|i| (i * i * 7 + i * 13 + seed * 31 + 5) % 256).collect()
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap()
}

/// `next` is what follows position `at` of a text whose reference logits are `want`.
fn same(next: &Next, want: &[Vec<f32>], at: usize, what: &str) {
    match next {
        Next::Logits(got) => {
            assert_eq!(got.len(), want[at].len(), "{what}: row length");
            let worst = got.iter().zip(&want[at]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 2e-3, "{what}: logits after position {at} differ by {worst}");
        }
        Next::Token(tok) => assert_eq!(*tok, argmax(&want[at]), "{what}: pick after position {at}"),
    }
}

#[test]
fn streams_match_the_single_lane_program() {
    let cfg = config();
    let (a, b) = (text(1, 40), text(2, 40));
    let mut drawn: Vec<usize> = Vec::new();
    // reference: each text alone, one token per run
    let want: Vec<Vec<Vec<f32>>> = {
        let Some(rt) = Runtime::cuda_capturable() else {
            eprintln!("no CUDA device: skipped");
            return;
        };
        let weights = SpinWeights::from_f32(&cfg, tensors(&cfg)).unwrap();
        let mut one = Lanes::new(&rt, &cfg, Weights::Host(&weights), 1, 1, StepOpts::default());
        // a sampling stream: b's first five tokens, then twelve drawn on the device
        one.reset(&rt, 0);
        let mut tok = b[4];
        for &id in &b[..4] {
            one.step(&rt, 0, id);
        }
        for n in 0..12 {
            let draw = Draw { temp: 0.9, topk: 20, u: uniform(7, n) };
            one.advance_drawn(&rt, &[Some(&[tok])], &[Some(draw)]);
            let logits = one.logits(&rt);
            tok = one.picks(&rt)[0];
            assert_eq!(tok, host_pick(&logits, &draw), "device and host draw {n}");
            drawn.push(tok);
        }
        [&a, &b]
            .into_iter()
            .map(|ids| {
                one.reset(&rt, 0);
                ids.iter().map(|&id| one.step(&rt, 0, id)).collect()
            })
            .collect()
    };
    let (want_a, want_b) = (&want[0], &want[1]);
    let sampling = Want::Sample { temp: 0.9, topk: 20, seed: 7 };

    let weights = SpinWeights::from_f32(&cfg, tensors(&cfg)).unwrap();
    let opts = ServeOpts { lanes: vec![1, 2], chunk: 8, ..ServeOpts::lanes(2) };
    let server = SpinServer::start(cfg.clone(), weights, opts).expect("server");
    assert_eq!((server.vocab(), server.lanes(), server.seq()), (256, 2, 64));
    assert!(server.open(Vec::new(), false).is_err(), "empty prompt");
    assert!(server.open(vec![256], false).is_err(), "token out of range");

    // a: 19 tokens (two chunks of 8, three single); b: greedy, 5 tokens (no chunk)
    let (sa, next) = server.open(a[..19].to_vec(), false).unwrap();
    same(&next, want_a, 18, "open a");
    let (sb, next) = server.open(b[..5].to_vec(), true).unwrap();
    assert!(matches!(next, Next::Token(_)), "a greedy stream gets tokens");
    same(&next, want_b, 4, "open b");
    assert!(sa.step(256).is_err(), "token out of range");

    // both stepped at once from two threads
    std::thread::scope(|s| {
        s.spawn(|| {
            for t in 19..30 {
                same(&sa.step(a[t]).unwrap(), want_a, t, "a beside b");
            }
        });
        s.spawn(|| {
            for t in 5..25 {
                same(&sb.step(b[t]).unwrap(), want_b, t, "b beside a");
            }
        });
    });

    // b dropped: a goes on alone
    drop(sb);
    for t in 30..34 {
        same(&sa.step(a[t]).unwrap(), want_a, t, "a after b was dropped");
    }

    // a third stream takes the lane: exactly one chunk, answered by the prefill program
    let (sc, next) = server.open(b[..8].to_vec(), false).unwrap();
    same(&next, want_b, 7, "open c");
    same(&sc.step(b[8]).unwrap(), want_b, 8, "c");
    same(&sa.step(a[34]).unwrap(), want_a, 34, "a beside c");

    // one stream more than lanes: its open waits until c is dropped
    std::thread::scope(|s| {
        let waiting = s.spawn(|| server.open(a[..3].to_vec(), true).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(!waiting.is_finished(), "a third stream of two lanes waits");
        same(&sa.step(a[35]).unwrap(), want_a, 35, "a while one waits");
        drop(sc);
        let (sd, next) = waiting.join().unwrap();
        same(&next, want_a, 2, "open d");
        same(&sd.step(a[3]).unwrap(), want_a, 3, "d");
        same(&sa.step(a[36]).unwrap(), want_a, 36, "a beside d");
    });

    // a sampling stream is answered with the tokens its seed gives, beside another stream or alone
    for round in 0..2 {
        let (ss, mut next) = server.open_as(b[..5].to_vec(), sampling).unwrap();
        for (n, &want) in drawn.iter().enumerate() {
            assert_eq!(next, Next::Token(want), "round {round}: draw {n}");
            if round == 0 && 37 + n < a.len() {
                same(&sa.step(a[37 + n]).unwrap(), want_a, 37 + n, "a beside a sampling stream");
            }
            next = ss.step(want).unwrap();
        }
    }
    drop(sa);
}
