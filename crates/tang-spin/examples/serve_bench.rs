//! Rate of a `SpinServer` with several streams, each on its own thread:
//! `serve_bench <weights> <streams> <steps> [greedy|sample] [gather µs]`. Every
//! stream opens on the same short prompt and feeds back the most likely
//! token (`greedy`: the device's pick, no logits read back; `sample`: the
//! device's draw at temperature 0.8 over the top 40).
use std::time::{Duration, Instant};

use tang_spin::{Next, ServeOpts, SpinConfig, SpinServer, SpinWeights, Want};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "serve_bench <weights> <streams> <steps> [greedy|sample] [gather µs]";
    let path = args.get(1).expect(usage);
    let streams: usize = args.get(2).and_then(|v| v.parse().ok()).expect(usage);
    let steps: usize = args.get(3).and_then(|v| v.parse().ok()).expect(usage);
    let greedy = args.iter().any(|a| a == "greedy");
    let sample = args.iter().any(|a| a == "sample");
    let cfg = SpinConfig::load(path).unwrap();
    let weights = SpinWeights::load(path, &cfg).unwrap();
    let mut opts = ServeOpts::lanes(16);
    if let Some(us) = args.get(4 + (greedy || sample) as usize).and_then(|v| v.parse().ok()) {
        opts.gather = Duration::from_micros(us);
    }
    let gather = opts.gather;
    let server = SpinServer::start(cfg.clone(), weights, opts).unwrap();
    let prompt: Vec<usize> = b"\n== History ==\n".iter().map(|&b| b as usize % cfg.vocab).collect();
    let pick = |next: Next| match next {
        Next::Token(t) => t,
        Next::Logits(l) => (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap(),
    };
    let t0 = Instant::now();
    let opened: Vec<f64> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..streams)
            .map(|n| {
                let want = match (greedy, sample) {
                    (true, _) => Want::Greedy,
                    (_, true) => Want::Sample { temp: 0.8, topk: 40, seed: n as u64 },
                    _ => Want::Logits,
                };
                let (server, prompt, pick) = (&server, &prompt, &pick);
                s.spawn(move || {
                    let t = Instant::now();
                    let (stream, next) = server.open_as(prompt.clone(), want).unwrap();
                    let open = t.elapsed().as_secs_f64();
                    let mut tok = pick(next);
                    for _ in 0..steps {
                        tok = pick(stream.step(tok).unwrap());
                    }
                    open
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let seconds = t0.elapsed().as_secs_f64();
    let st = server.stats().unwrap();
    let total = streams * steps;
    println!(
        "serve_bench: {streams} streams x {steps} steps{} (gather {} µs) in {seconds:.2}s: {:.1} tokens/s in all, {:.1} per stream; open {:.1} ms mean",
        if greedy { ", greedy" } else if sample { ", device sampling" } else { "" },
        gather.as_micros(),
        total as f64 / seconds,
        total as f64 / seconds / streams as f64,
        1e3 * opened.iter().sum::<f64>() / streams as f64
    );
    println!(
        "server: {} runs, {:.2} lanes stepped per run, {:.2} ms/run in the program and its read-back, {:.3} ms/run waiting for streams, {:.3} ms/run elsewhere (hand-off, clients)",
        st.runs,
        st.tokens as f64 / st.runs.max(1) as f64,
        1e3 * st.busy / st.runs.max(1) as f64,
        1e3 * st.gathering / st.runs.max(1) as f64,
        1e3 * (seconds - st.busy - st.gathering) / st.runs.max(1) as f64
    );
}
