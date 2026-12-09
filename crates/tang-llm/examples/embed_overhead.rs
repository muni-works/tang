//! What the embeddings telemetry costs per request, on a tiny random Qwen3 on the CPU (so
//! per-request overhead is as large a share as it gets). Run it with and without
//! `--features otel` (export off: nothing calls `telemetry::init`) and compare.
//! `embed_overhead [requests] [keep_dir]` (`keep_dir`: write the tiny model there and keep it,
//! e.g. to `tang-llm serve` it).
use std::time::Instant;
use tang_compute::CpuDevice;
use tang_llm::engine::Engine;
use tang_llm::model::Dtype;
use tang_llm::telemetry::{End, Trace};

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    let keep = std::env::args().nth(2).map(std::path::PathBuf::from);
    let dir = keep.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("tang-embed-overhead-{}", std::process::id()))
    });
    tang_llm::ext::parity::tiny_checkpoint(&dir).unwrap();
    // A word-level tokenizer over the tiny vocab (256 ids).
    let vocab: serde_json::Map<String, serde_json::Value> = (0..256)
        .map(|i| (format!("w{i}"), serde_json::json!(i)))
        .collect();
    let tok = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}"#,
    )
    .unwrap();
    let e = Engine::load(CpuDevice::new(), &dir, 512, Dtype::F32).unwrap();
    // 32 inputs of 24 tokens a request.
    let text: String = (0..24).map(|i| format!("w{} ", (i * 7) % 256)).collect();
    let inputs = vec![text; 32];
    let headers = axum::http::HeaderMap::new();
    let run = |reps: usize| {
        let t = Instant::now();
        for _ in 0..reps {
            let mut trace = Trace::incoming(&headers, "interactive", "m", None);
            trace.dequeued(|| 0);
            let mut st = tang_llm::embed::Stats::default();
            e.embed(&inputs, None, &mut st).unwrap();
            trace.finish_embed(&st, End::Ok, None);
        }
        t.elapsed().as_secs_f64() / reps as f64
    };
    run(n / 10);
    let per = run(n);
    // The hooks alone, around a recorded request.
    let mut st = tang_llm::embed::Stats::default();
    e.embed(&inputs, None, &mut st).unwrap();
    let t = Instant::now();
    let hooks = 1_000_000;
    for _ in 0..hooks {
        let mut trace = Trace::incoming(&headers, "interactive", "m", None);
        trace.dequeued(|| 0);
        trace.finish_embed(std::hint::black_box(&st), End::Ok, None);
    }
    println!(
        "otel feature: {}  {:.1} µs/request end to end ({n} requests of 32x24 tokens), \
         hooks alone {:.1} ns/request",
        cfg!(feature = "otel"),
        per * 1e6,
        t.elapsed().as_secs_f64() / hooks as f64 * 1e9
    );
    if keep.is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
