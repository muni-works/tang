# cram-lm — LM-predicted lossless text (prototype)

A tang-llm model predicts each next token. The logits become an integer frequency table, and a 64-bit adaptive rANS codes the token under it. `lmzip encode|decode|qdump`; see `src/bin/lmzip.rs`.

cram-codec's `rans` sends a static 14-bit table with each block. An LM needs a fresh table per symbol over a 49k–150k vocabulary, so this crate carries `rans64` with 24-bit tables; it is the same Giesen construction, made wider. cram-codec itself is untouched.

## Results (mew, 3090 shared with prod; 2026-12-15)

Sample: 223 Simple English Wikipedia bodies from lore `ws` (`rowid % 997 == 3`), 443,108 B / 436,646 chars.

### Size (stream only; the model ships separately)

| coder | bytes | bpc | % of raw |
|---|---|---|---|
| zstd -19 | 143,628 | 2.63 | 32.4 |
| xz -9e | 137,664 | 2.52 | 31.1 |
| bzip2 -9 | 135,009 | 2.47 | 30.5 |
| 7z PPMd o16 | 122,453 | 2.24 | 27.6 |
| SmolLM2-135M q4, block 512 | 70,193 | 1.29 | 15.8 |
| SmolLM2-360M q4, block 512 | 64,521 | 1.18 | 14.6 |
| **SmolLM2-135M bf16, block 512** | **61,204** | **1.12** | **13.8** |

- Model sizes: 135M is 270 MB in bf16; 360M is 720 MB in bf16 (about 200 MB in q4).
- Qwen3-0.6B and 360M in bf16 could not be loaded: only about 1.4 GB of the GPU was free.
- Longer blocks help. On a 46 KB subset with 135M bf16: block 128 gives 1.25 bpc, block 256 gives 1.09, block 1024 gives 0.93.
- Each block's rANS state costs 8 bytes, about 4% at block 512.

### Determinism

I compared hashes of the per-position frequency table and of the raw logits (`qdump`).

| comparison | tables differing |
|---|---|
| CUDA step path, run A vs run B | 0 / 5717 (raw logits bit-identical) |
| CUDA step path, batch 1 vs batch 8 | 0 / 5717 (raw logits bit-identical) |
| CUDA prefill vs CUDA step, qbits 8 | 5717 / 5717 |
| same, qbits 0 (1-nat steps), clip 6 nats | 2023 / 5717 |
| CPU vs CUDA, qbits 0, clip 6 | 43 / 64 (raw logits: 64 / 64) |

- **Level reached:** exact only when the encoder runs the decoder's own step path, on the same GPU, with the same binary. Batch size does not matter there.
- Coarse logit quantization does not fix a cross-path mismatch. One flipped bin anywhere in the vocabulary changes the table, and one bad table ruins the rest of the block.
- Cross-device exactness would need an integer or fixed-point transformer, like cram's learned model. Not attempted.
- Thread count: tang's CPU backend is single-threaded scalar code, so there is no thread knob to vary. Not tested.

### Speed (SmolLM2-135M bf16, 46 KB subset, all round-trips byte-exact)

| config | decode KB/s |
|---|---|
| CUDA batch 1 | 0.07 |
| CUDA batch 8, block 256 | 0.86 |
| CUDA batch 32, block 256 | 1.02 |
| CUDA batch 64, block 256 | 1.06 |
| CUDA batch 16, block 1024 | 1.08 |
| CPU (tang reference backend) | ≈0.002 (64 tokens in 100 s) |

At 1 KB/s, a 650 MB text pack takes about 7.5 days to decode. The model is tiny, so the GPU is not the limit. The cost is tang's per-step overhead (≈70 ms per step at batch 1, ≈200 ms at batch 64, on a GPU shared with prod). Rebuilding the table on the host (u64 integer math) is not the bottleneck.
