//! Embedding-pass timings on CUDA: the projections at embedding shapes, prefill attention,
//! and whole `embed_last` batches. `embed_bench <Qwen3-Embedding dir>`.
use std::time::Instant;
use tang_compute::{ComputeDevice, CudaComputeDevice};
use tang_llm::model::{Dtype, Model};

fn time(dev: &CudaComputeDevice, name: &str, flops: f64, f: impl Fn()) -> f64 {
    f();
    dev.sync();
    let reps = 5;
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    dev.sync();
    let per = t.elapsed().as_secs_f64() / reps as f64;
    println!(
        "{name:<40} {:>9.2} ms  {:>6.2} TFLOP/s",
        per * 1e3,
        flops / per / 1e12
    );
    per
}

fn main() {
    let dir = std::env::args().nth(1).expect("model dir");
    let model = Model::load(
        CudaComputeDevice::new().unwrap(),
        std::path::Path::new(&dir),
        8192,
        Dtype::Bf16,
    )
    .unwrap();
    let dev = &model.dev;
    let m = 8192;
    for tf32 in [false, true] {
        dev.set_tf32(tf32);
        for &(k, n) in &[(1024, 4096), (1024, 6144), (3072, 1024), (2048, 1024)] {
            let x = dev.upload(&vec![0.01f32; m * k]);
            let w = dev.upload_bf16(&vec![0x3c00u16; k * n]);
            time(
                dev,
                &format!("linear bf16 {m}x{k}x{n} tf32={tf32}"),
                2.0 * (m * k * n) as f64,
                || {
                    dev.linear(&x, &w, m, k, n);
                },
            );
        }
    }
    let fl_tok = 2.0 * 440e6;
    for tf32 in [false, true] {
        dev.set_tf32(tf32);
        for &(n, len) in &[
            (1usize, 256usize),
            (8, 256),
            (32, 256),
            (1, 2048),
            (128, 64),
        ] {
            let seqs: Vec<Vec<u32>> = (0..n)
                .map(|i| {
                    (0..len)
                        .map(|t| ((i * 7919 + t * 104729) % 150000) as u32)
                        .collect()
                })
                .collect();
            let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
            let per = time(
                dev,
                &format!("embed_last {n}x{len} tf32={tf32}"),
                fl_tok * (n * len) as f64,
                || {
                    model.embed_last(&refs).unwrap();
                },
            );
            println!("{:>40} {:>9.1} passages/s", "", n as f64 / per);
        }
    }
}
