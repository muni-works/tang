//! Merged embeddings requests (`Engine::embed_batch`) give what each request gets alone, on a
//! tiny random Qwen3 on the CPU: mixed sizes across pass boundaries, per-request `dimensions`,
//! and a bad request among good ones.
use tang_compute::CpuDevice;
use tang_llm::engine::Engine;
use tang_llm::model::Dtype;

fn engine(dir: &std::path::Path) -> Engine<CpuDevice> {
    tang_llm::ext::parity::tiny_checkpoint(dir).unwrap();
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
    Engine::load(CpuDevice::new(), dir, 8192, Dtype::F32).unwrap()
}

fn text(seed: usize, len: usize) -> String {
    (0..len)
        .map(|i| format!("w{} ", (seed * 31 + i * 7) % 256))
        .collect()
}

type Answer = Result<(Vec<Vec<f32>>, usize), String>;

#[test]
fn merged_requests_match_each_alone() {
    let dir = std::env::temp_dir().join(format!("tang-embed-merge-{}", std::process::id()));
    let e = engine(&dir);
    // 40 inputs of 200 tokens cross a pass (32 blocks of 256 a pass); the last request's
    // dims are past the width, an empty input fails its own request only.
    let reqs: Vec<(Vec<String>, Option<usize>)> = vec![
        ((0..3).map(|i| text(i, 9)).collect(), None),
        ((0..40).map(|i| text(100 + i, 200)).collect(), Some(16)),
        (vec![text(7, 1)], Some(8)),
        (vec![text(8, 5), String::new()], None),
        ((0..5).map(|i| text(200 + i, 60)).collect(), Some(32)),
        (vec![text(9, 3)], Some(1 << 20)),
    ];
    let alone: Vec<Answer> = reqs
        .iter()
        .map(|(inp, d)| {
            let mut st = Default::default();
            e.embed(inp, *d, &mut st).map_err(|e| e.to_string())
        })
        .collect();
    let refs: Vec<(&[String], Option<usize>)> =
        reqs.iter().map(|(i, d)| (i.as_slice(), *d)).collect();
    let mut merged: Vec<Option<Answer>> = vec![None; reqs.len()];
    let mut order = Vec::new();
    let mut passes = Vec::new();
    e.embed_batch(&refs, &mut |i, r, st| {
        assert!(merged[i].is_none(), "request {i} answered twice");
        merged[i] = Some(r.map_err(|e| e.to_string()));
        order.push(i);
        passes.push(st.passes.clone());
    });
    // Bad requests answer before any pass; the rest in order.
    assert_eq!(order, vec![3, 5, 0, 1, 2, 4]);
    for (i, (a, m)) in alone.iter().zip(&merged).enumerate() {
        let m = m.as_ref().unwrap();
        match (a, m) {
            (Ok((va, na)), Ok((vm, nm))) => {
                assert_eq!(na, nm, "request {i} tokens");
                assert_eq!(va.len(), vm.len());
                for (x, y) in va.iter().zip(vm) {
                    assert_eq!(x.len(), y.len());
                    for (p, q) in x.iter().zip(y) {
                        assert!((p - q).abs() < 1e-5, "request {i}: {p} vs {q}");
                    }
                }
            }
            (Err(ea), Err(em)) => assert_eq!(ea, em),
            _ => panic!("request {i}: alone {a:?} merged {m:?}"),
        }
    }
    // The first pass is shared by requests 0 and 1, and metered once.
    let p0 = &passes[2][0];
    assert_eq!((p0.requests, p0.own, p0.metered), (2, 3, true));
    let p1 = &passes[3][0];
    assert_eq!(
        (p1.requests, p1.own, p1.metered, p1.seqs),
        (2, 29, false, 32)
    );
    let metered: usize = passes
        .iter()
        .flatten()
        .filter(|p| p.metered)
        .map(|p| p.seqs)
        .sum();
    assert_eq!(
        metered,
        3 + 40 + 1 + 5,
        "every sequence metered exactly once"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
