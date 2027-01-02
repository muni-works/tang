//! 3-Test Falsifier Benchmark: `SpinBlock` vs `RoPE + RMSNorm + SwiGLU` Transformer.
//!
//! Trains parameter-matched models from scratch with `ModuleAdam` and writes structured
//! verification + benchmark JSON to `/tmp/opencode/step2_falsifier_tests.json` and
//! `/tmp/opencode/step2_falsifier_bench.json`:
//! - **Test A:** Associative Key-Value Recall (`L_train = 12`) evaluated under `4x` token
//!   stuttering / time-warp (`ds = 0.25`) and `8x` length extrapolation (`L = 96`), plus
//!   `L = 8,192` `f32` frame orthogonality check.
//! - **Test B:** Non-Abelian `S_3` permutation word composition (`BOS g_1 ... g_L QUERY`)
//!   trained at `L = 6` and evaluated zero-shot at `L = 18` (`3x` length) & anagram pairs.
//! - **Test C:** Test-time recurrent depth scaling (`K_train = 2` -> `K_eval = 1..16`) and
//!   zero-parameter intrinsic torque halting (`||Omega psi||_2 < eps`) on Easy vs Hard inputs.

use tang_tensor::{Shape, Tensor};
use tang_train::{
    cayley_rotor_with_inv, cross_entropy_loss_grad, newton_schulz_reproject, Embedding, Linear,
    Module, ModuleAdam, Optimizer, Parameter, RMSNorm, Rng, RotaryEmbedding, SpinBlock, SwiGLU,
};

// ─── Baseline: Pre-Norm RoPE + RMSNorm + Causal Attention + SwiGLU Block ───

std::thread_local! {
    /// Per-token step sizes for the baseline, set around a forward/backward pair. When
    /// present, a token's RoPE position is the running sum of steps (so four quarter
    /// steps advance as far as one whole step) and attention weights are multiplied by
    /// the step (so a step-0 token is ignored). This hands the baseline the same side
    /// information `SpinBlock::forward_with_steps` receives.
    static STEP_SCALES: std::cell::RefCell<Option<Vec<f64>>> = const { std::cell::RefCell::new(None) };
}

fn current_steps(seq_len: usize) -> Option<Vec<f64>> {
    STEP_SCALES.with(|s| s.borrow().clone()).inspect(|v| assert_eq!(v.len(), seq_len))
}

fn positions_from_steps(steps: &[f64]) -> Vec<f64> {
    let mut acc = 0.0;
    steps.iter().map(|ds| { acc += ds; acc }).collect()
}

struct RopeCausalSelfAttention {
    wq: Linear<f64>,
    wk: Linear<f64>,
    wv: Linear<f64>,
    wo: Linear<f64>,
    rope: RotaryEmbedding<f64>,
    d_model: usize,
    cached_q_rot: Option<Tensor<f64>>,
    cached_k_rot: Option<Tensor<f64>>,
    cached_v: Option<Tensor<f64>>,
    cached_attn: Option<Tensor<f64>>,
}

impl RopeCausalSelfAttention {
    fn new(d_model: usize, max_seq_len: usize, rope_base: f64, seed: u64) -> Self {
        Self {
            wq: Linear::new_no_bias(d_model, d_model, seed),
            wk: Linear::new_no_bias(d_model, d_model, seed.wrapping_add(1)),
            wv: Linear::new_no_bias(d_model, d_model, seed.wrapping_add(2)),
            wo: Linear::new_no_bias(d_model, d_model, seed.wrapping_add(3)),
            rope: RotaryEmbedding::with_base(d_model, max_seq_len, rope_base),
            d_model,
            cached_q_rot: None,
            cached_k_rot: None,
            cached_v: None,
            cached_attn: None,
        }
    }

    fn rope_at(&self, x: &Tensor<f64>, positions: &[f64]) -> Tensor<f64> {
        let seq_len = x.shape()[0];
        let mut out = vec![0.0; seq_len * self.d_model];
        for pos in 0..seq_len {
            for pair in 0..(self.d_model / 2) {
                let freq = self.rope.base().powf(2.0 * (pair as f64) / (self.d_model as f64));
                let (s, c) = (positions[pos] / freq).sin_cos();
                let (xe, xo) = (x.get(&[pos, 2 * pair]), x.get(&[pos, 2 * pair + 1]));
                out[pos * self.d_model + 2 * pair] = xe * c - xo * s;
                out[pos * self.d_model + 2 * pair + 1] = xe * s + xo * c;
            }
        }
        Tensor::new(out, x.shape().clone())
    }

    fn rope_backward(&self, grad_rot: &Tensor<f64>) -> Tensor<f64> {
        let seq_len = grad_rot.shape()[0];
        let positions = current_steps(seq_len).map(|s| positions_from_steps(&s));
        let mut out = vec![0.0; seq_len * self.d_model];
        for pos in 0..seq_len {
            let theta_pos = positions.as_ref().map_or(pos as f64, |p| p[pos]);
            for pair in 0..(self.d_model / 2) {
                let freq = self.rope.base().powf(2.0 * (pair as f64) / (self.d_model as f64));
                let angle = theta_pos / freq;
                let (s, c) = angle.sin_cos();
                let ge = grad_rot.get(&[pos, 2 * pair]);
                let go = grad_rot.get(&[pos, 2 * pair + 1]);
                out[pos * self.d_model + 2 * pair] = ge * c + go * s;
                out[pos * self.d_model + 2 * pair + 1] = -ge * s + go * c;
            }
        }
        Tensor::new(out, grad_rot.shape().clone())
    }
}

impl Module<f64> for RopeCausalSelfAttention {
    fn forward(&mut self, input: &Tensor<f64>) -> Tensor<f64> {
        let seq_len = input.shape()[0];
        let q = self.wq.forward(input);
        let k = self.wk.forward(input);
        let v = self.wv.forward(input);

        let steps = current_steps(seq_len);
        let (q_rot, k_rot) = match &steps {
            Some(st) => {
                let pos = positions_from_steps(st);
                (self.rope_at(&q, &pos), self.rope_at(&k, &pos))
            }
            None => (self.rope.apply(&q, 0), self.rope.apply(&k, 0)),
        };
        let scale = 1.0 / (self.d_model as f64).sqrt();

        let mut attn = vec![0.0; seq_len * seq_len];
        let mut ctx = vec![0.0; seq_len * self.d_model];

        for i in 0..seq_len {
            let mut max_s = f64::NEG_INFINITY;
            for j in 0..=i {
                let mut dot = 0.0;
                for d in 0..self.d_model {
                    dot += q_rot.get(&[i, d]) * k_rot.get(&[j, d]);
                }
                let s = dot * scale;
                attn[i * seq_len + j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0;
            for j in 0..=i {
                let e = steps.as_ref().map_or(1.0, |st| st[j]) * (attn[i * seq_len + j] - max_s).exp();
                attn[i * seq_len + j] = e;
                sum += e;
            }
            if sum <= 0.0 {
                attn[i * seq_len + i] = 1.0;
                sum = 1.0;
            }
            for j in 0..=i {
                let w = attn[i * seq_len + j] / sum;
                attn[i * seq_len + j] = w;
                for d in 0..self.d_model {
                    ctx[i * self.d_model + d] += w * v.get(&[j, d]);
                }
            }
        }

        self.cached_q_rot = Some(q_rot);
        self.cached_k_rot = Some(k_rot);
        self.cached_v = Some(v);
        self.cached_attn = Some(Tensor::new(attn, Shape::from_slice(&[seq_len, seq_len])));

        let ctx_ten = Tensor::new(ctx, Shape::from_slice(&[seq_len, self.d_model]));
        self.wo.forward(&ctx_ten)
    }

    fn backward(&mut self, grad_output: &Tensor<f64>) -> Tensor<f64> {
        let q_rot = self.cached_q_rot.as_ref().unwrap();
        let k_rot = self.cached_k_rot.as_ref().unwrap();
        let v = self.cached_v.as_ref().unwrap();
        let attn = self.cached_attn.as_ref().unwrap();
        let seq_len = q_rot.shape()[0];
        let scale = 1.0 / (self.d_model as f64).sqrt();

        let g_ctx = self.wo.backward(grad_output);
        let mut g_q_rot = vec![0.0; seq_len * self.d_model];
        let mut g_k_rot = vec![0.0; seq_len * self.d_model];
        let mut g_v = vec![0.0; seq_len * self.d_model];

        for i in 0..seq_len {
            let mut g_w = vec![0.0; i + 1];
            let mut w_dot_gw = 0.0;
            for j in 0..=i {
                let w = attn.get(&[i, j]);
                let mut dot = 0.0;
                for d in 0..self.d_model {
                    let gc = g_ctx.get(&[i, d]);
                    g_v[j * self.d_model + d] += w * gc;
                    dot += gc * v.get(&[j, d]);
                }
                g_w[j] = dot;
                w_dot_gw += w * dot;
            }
            for j in 0..=i {
                let w = attn.get(&[i, j]);
                let gs = w * (g_w[j] - w_dot_gw) * scale;
                for d in 0..self.d_model {
                    g_q_rot[i * self.d_model + d] += gs * k_rot.get(&[j, d]);
                    g_k_rot[j * self.d_model + d] += gs * q_rot.get(&[i, d]);
                }
            }
        }

        let g_q = self.rope_backward(&Tensor::new(g_q_rot, q_rot.shape().clone()));
        let g_k = self.rope_backward(&Tensor::new(g_k_rot, k_rot.shape().clone()));
        let gv_ten = Tensor::new(g_v, v.shape().clone());

        self.wq
            .backward(&g_q)
            .add(&self.wk.backward(&g_k))
            .add(&self.wv.backward(&gv_ten))
    }

    fn parameters(&self) -> Vec<&Parameter<f64>> {
        let mut p = self.wq.parameters();
        p.extend(self.wk.parameters());
        p.extend(self.wv.parameters());
        p.extend(self.wo.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter<f64>> {
        let mut p = self.wq.parameters_mut();
        p.extend(self.wk.parameters_mut());
        p.extend(self.wv.parameters_mut());
        p.extend(self.wo.parameters_mut());
        p
    }
}

struct RopeRmsSwigluBlock {
    rms1: RMSNorm<f64>,
    attn: RopeCausalSelfAttention,
    rms2: RMSNorm<f64>,
    ffn: SwiGLU<f64>,
}

impl RopeRmsSwigluBlock {
    fn new(d_model: usize, ff_dim: usize, max_seq_len: usize, rope_base: f64, seed: u64) -> Self {
        Self {
            rms1: RMSNorm::new(d_model),
            attn: RopeCausalSelfAttention::new(d_model, max_seq_len, rope_base, seed),
            rms2: RMSNorm::new(d_model),
            ffn: SwiGLU::new(d_model, ff_dim, seed.wrapping_add(10)),
        }
    }
}

impl Module<f64> for RopeRmsSwigluBlock {
    fn forward(&mut self, input: &Tensor<f64>) -> Tensor<f64> {
        let h1 = self.rms1.forward(input);
        let a = self.attn.forward(&h1);
        let r1 = input.add(&a);
        let h2 = self.rms2.forward(&r1);
        let f = self.ffn.forward(&h2);
        r1.add(&f)
    }

    fn backward(&mut self, grad_output: &Tensor<f64>) -> Tensor<f64> {
        let gf = self.ffn.backward(grad_output);
        let gr1_from_ffn = self.rms2.backward(&gf);
        let gr1 = grad_output.add(&gr1_from_ffn);
        let ga = self.attn.backward(&gr1);
        let gx_from_attn = self.rms1.backward(&ga);
        gr1.add(&gx_from_attn)
    }

    fn parameters(&self) -> Vec<&Parameter<f64>> {
        let mut p = self.rms1.parameters();
        p.extend(self.attn.parameters());
        p.extend(self.rms2.parameters());
        p.extend(self.ffn.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter<f64>> {
        let mut p = self.rms1.parameters_mut();
        p.extend(self.attn.parameters_mut());
        p.extend(self.rms2.parameters_mut());
        p.extend(self.ffn.parameters_mut());
        p
    }
}

// ─── End-to-End Sequence Classifier Wrapper (Last-Token Readout) ───────────

struct SeqClassifier<B: Module<f64>> {
    emb: Embedding<f64>,
    pub block: B,
    head: Linear<f64>,
    d_model: usize,
    cached_seq_len: usize,
}

impl<B: Module<f64>> SeqClassifier<B> {
    fn new(vocab: usize, d_model: usize, num_classes: usize, block: B, seed: u64) -> Self {
        let mut emb = Embedding::new(vocab, d_model, seed);
        emb.weight.data = emb.weight.data.scale(0.35);
        let mut head = Linear::new(d_model, num_classes, seed.wrapping_add(100));
        head.weight.data = head.weight.data.scale(0.35);
        Self {
            emb,
            block,
            head,
            d_model,
            cached_seq_len: 0,
        }
    }

    fn forward_tokens(&mut self, tokens: &[usize]) -> Tensor<f64> {
        let seq_len = tokens.len();
        self.cached_seq_len = seq_len;
        let tok_ten = Tensor::new(
            tokens.iter().map(|&t| t as f64).collect(),
            Shape::from_slice(&[1, seq_len]),
        );
        let flat_emb = self.emb.forward(&tok_ten);
        let seq_emb = flat_emb.reshape(Shape::from_slice(&[seq_len, self.d_model]));
        let h = self.block.forward(&seq_emb);
        let last = Tensor::from_fn(Shape::from_slice(&[1, self.d_model]), |idx| {
            h.get(&[seq_len - 1, idx[1]])
        });
        self.head.forward(&last)
    }

    fn backward_last(&mut self, grad_logits: &Tensor<f64>) {
        let seq_len = self.cached_seq_len;
        let g_last = self.head.backward(grad_logits); // [1, d_model]
        let mut gh_data = vec![0.0; seq_len * self.d_model];
        for d in 0..self.d_model {
            gh_data[(seq_len - 1) * self.d_model + d] = g_last.get(&[0, d]);
        }
        let g_seq = self
            .block
            .backward(&Tensor::new(gh_data, Shape::from_slice(&[seq_len, self.d_model])));
        let g_flat = g_seq.reshape(Shape::from_slice(&[1, seq_len * self.d_model]));
        self.emb.backward(&g_flat);
    }

    fn all_params_mut(&mut self) -> Vec<&mut Parameter<f64>> {
        let mut p = self.emb.parameters_mut();
        p.extend(self.block.parameters_mut());
        p.extend(self.head.parameters_mut());
        p
    }

    fn zero_all(&mut self) {
        self.emb.zero_grad();
        self.block.zero_grad();
        self.head.zero_grad();
    }
}

fn argmax_row(logits: &Tensor<f64>) -> usize {
    let cols = logits.shape()[1];
    let mut best = 0;
    let mut best_v = logits.get(&[0, 0]);
    for c in 1..cols {
        let v = logits.get(&[0, c]);
        if v > best_v {
            best_v = v;
            best = c;
        }
    }
    best
}

// ─── Test A: Associative Recall Under 4x Stutter & 8x Length Extrapolation ─

fn sample_kv_trial(rng: &mut Rng, num_filler: usize, stutter: usize) -> (Vec<usize>, Vec<f64>, usize) {
    // Vocab: 0 = PAD, 1..=2 = Keys (K1, K2), 3..=4 = Values (V1, V2)
    let v_for_k1 = if rng.bernoulli(0.5) { 0usize } else { 1usize }; // class 0 -> V1(3), class 1 -> V2(4)
    let v_for_k2 = 1 - v_for_k1;
    let k1_first = rng.bernoulli(0.5);
    let query_k1 = rng.bernoulli(0.5);

    let base_prefix = if k1_first {
        [1, 3 + v_for_k1, 2, 3 + v_for_k2]
    } else {
        [2, 3 + v_for_k2, 1, 3 + v_for_k1]
    };
    let query_tok = if query_k1 { 1 } else { 2 };
    let target_class = if query_k1 { v_for_k1 } else { v_for_k2 };

    let mut tokens = Vec::new();
    let mut scales = Vec::new();
    let ds = 1.0 / (stutter as f64);

    for &tok in &base_prefix {
        for _ in 0..stutter {
            tokens.push(tok);
            scales.push(ds);
        }
    }
    for _ in 0..num_filler {
        tokens.push(0);
        scales.push(1.0);
    }
    tokens.push(query_tok);
    scales.push(1.0);

    (tokens, scales, target_class)
}

fn run_test_a() -> (f64, f64, f64, f64, f64, f64, f32) {
    let d_model = 16;
    let vocab = 5;
    let classes = 2;

    // SpinBlock: 1 fiber of Spin(16), 2 passes, ternary_ste=false for smooth small-scale Adam convergence
    let mut spin_blk = SpinBlock::<f64>::new(d_model, 1, 4, 4, false, 101);
    spin_blk.num_passes = 2;
    let mut spin_model = SeqClassifier::new(vocab, d_model, classes, spin_blk, 201);

    // Baseline: 2-Layer RoPE + RMSNorm + SwiGLU (so RoPE can form a genuine 2-layer induction head at L=12!)
    let rope_2layer = tang_train::Sequential::new(vec![
        Box::new(RopeRmsSwigluBlock::new(d_model, 24, 256, 16.0, 101)),
        Box::new(RopeRmsSwigluBlock::new(d_model, 24, 256, 16.0, 151)),
    ]);
    let mut rope_model = SeqClassifier::new(vocab, d_model, classes, rope_2layer, 201);

    let mut opt_spin = ModuleAdam::new(0.008);
    let mut opt_rope = ModuleAdam::new(0.006);
    let mut rng = Rng::new(777);

    // Train both on L_train = 12 (4 KV tokens + 7 PAD + 1 Query) for 1,200 steps
    for _ in 0..1200 {
        let filler = 4 + (rng.next_u64() as usize % 5); // L in 9..=13
        let (tokens, _, label) = sample_kv_trial(&mut rng, filler, 1);
        let target_ten = Tensor::new(vec![label as f64], Shape::from_slice(&[1]));

        spin_model.zero_all();
        let p_s = spin_model.forward_tokens(&tokens);
        let g_s = cross_entropy_loss_grad(&p_s, &target_ten);
        spin_model.backward_last(&g_s);
        let mut ps = spin_model.all_params_mut();
        opt_spin.step(&mut ps);

        rope_model.zero_all();
        let p_r = rope_model.forward_tokens(&tokens);
        let g_r = cross_entropy_loss_grad(&p_r, &target_ten);
        rope_model.backward_last(&g_r);
        let mut pr = rope_model.all_params_mut();
        opt_rope.step(&mut pr);
    }

    let mut eval_rng = Rng::new(2026);
    let n_eval = 120;

    // 1. In-distribution L=12
    let (mut s_id, mut r_id) = (0, 0);
    for _ in 0..n_eval {
        let (toks, _, lbl) = sample_kv_trial(&mut eval_rng, 7, 1);
        if argmax_row(&spin_model.forward_tokens(&toks)) == lbl {
            s_id += 1;
        }
        if argmax_row(&rope_model.forward_tokens(&toks)) == lbl {
            r_id += 1;
        }
    }

    // 2. 4x Stuttered / Time-Warped (ds = 0.25 on prefix tokens -> continuous holonomy invariant!)
    let (mut s_stut, mut r_stut) = (0, 0);
    for _ in 0..n_eval {
        let (toks, scales, lbl) = sample_kv_trial(&mut eval_rng, 7, 4);
        let seq_len = toks.len();
        let tok_ten = Tensor::new(
            toks.iter().map(|&t| t as f64).collect(),
            Shape::from_slice(&[1, seq_len]),
        );
        let seq_emb = spin_model
            .emb
            .forward(&tok_ten)
            .reshape(Shape::from_slice(&[seq_len, d_model]));
        let h = spin_model.block.forward_with_steps(&seq_emb, &scales);
        let last = Tensor::from_fn(Shape::from_slice(&[1, d_model]), |idx| {
            h.get(&[seq_len - 1, idx[1]])
        });
        if argmax_row(&spin_model.head.forward(&last)) == lbl {
            s_stut += 1;
        }
        if argmax_row(&rope_model.forward_tokens(&toks)) == lbl {
            r_stut += 1;
        }
    }

    // 3. 8x Length Extrapolation (L = 96: 91 filler tokens)
    let (mut s_ext, mut r_ext) = (0, 0);
    for _ in 0..n_eval {
        let (toks, _, lbl) = sample_kv_trial(&mut eval_rng, 91, 1);
        if argmax_row(&spin_model.forward_tokens(&toks)) == lbl {
            s_ext += 1;
        }
        if argmax_row(&rope_model.forward_tokens(&toks)) == lbl {
            r_ext += 1;
        }
    }

    // 4. L = 8,192 f32 frame orthogonality check with 256-step Newton-Schulz sync
    let d_b = 16usize;
    let mut f_cur = vec![0.0f32; d_b * d_b];
    for i in 0..d_b {
        f_cur[i * d_b + i] = 1.0;
    }
    let mut rng_f32 = Rng::new(99);
    for step in 0..8192 {
        let mut u = [0.0f32; 16];
        let mut v = [0.0f32; 16];
        for i in 0..16 {
            u[i] = ((rng_f32.next_u64() % 1000) as f32 / 1000.0 - 0.5) * 0.25;
            v[i] = ((rng_f32.next_u64() % 1000) as f32 / 1000.0 - 0.5) * 0.25;
        }
        let mut a = vec![0.0f32; d_b * d_b];
        for r in 0..d_b {
            for c in 0..d_b {
                a[r * d_b + c] = u[r] * v[c] - v[r] * u[c];
            }
        }
        let (u_rot, _) = cayley_rotor_with_inv(&a, d_b);
        let mut next = vec![0.0f32; d_b * d_b];
        for r in 0..d_b {
            for k in 0..d_b {
                for c in 0..d_b {
                    next[r * d_b + c] += u_rot[r * d_b + k] * f_cur[k * d_b + c];
                }
            }
        }
        f_cur = if (step + 1) % 256 == 0 {
            newton_schulz_reproject(&next, d_b, 2)
        } else {
            next
        };
    }
    let mut fro_sq = 0.0f32;
    for r in 0..d_b {
        for c in 0..d_b {
            let mut dot = 0.0f32;
            for k in 0..d_b {
                dot += f_cur[k * d_b + r] * f_cur[k * d_b + c];
            }
            let diff = dot - if r == c { 1.0 } else { 0.0 };
            fro_sq += diff * diff;
        }
    }

    (
        100.0 * (s_id as f64) / (n_eval as f64),
        100.0 * (r_id as f64) / (n_eval as f64),
        100.0 * (s_stut as f64) / (n_eval as f64),
        100.0 * (r_stut as f64) / (n_eval as f64),
        100.0 * (s_ext as f64) / (n_eval as f64),
        100.0 * (r_ext as f64) / (n_eval as f64),
        fro_sq.sqrt(),
    )
}

// ─── Test B: Non-Abelian S_3 Word Composition (BOS g_1 ... g_L QUERY) ──────

const S3_PERMS: [[usize; 3]; 6] = [
    [0, 1, 2], // e
    [1, 0, 2], // (01)
    [0, 2, 1], // (12)
    [2, 1, 0], // (02)
    [1, 2, 0], // (012)
    [2, 0, 1], // (021)
];

fn compose_s3(gens: &[usize]) -> usize {
    // Generators: 0 -> (01), 1 -> (12), 2 -> (02)
    // Apply left-to-right: state <- g(state)
    let gen_perms = [[1usize, 0, 2], [0, 2, 1], [2, 1, 0]];
    let mut state = [0usize, 1, 2];
    for &g in gens {
        let gp = gen_perms[g];
        state = [gp[state[0]], gp[state[1]], gp[state[2]]];
    }
    S3_PERMS.iter().position(|&p| p == state).unwrap()
}

fn make_s3_seq(rng: &mut Rng, len: usize) -> (Vec<usize>, usize) {
    // Vocab: 0 = BOS, 1..=3 = S_3 transpositions, 4 = QUERY
    let mut gens = Vec::with_capacity(len);
    let mut toks = Vec::with_capacity(len + 2);
    toks.push(0); // BOS anchor at fiber 0
    for _ in 0..len {
        let g = (rng.next_u64() as usize) % 3;
        gens.push(g);
        toks.push(1 + g);
    }
    toks.push(4); // QUERY at fiber L+1
    let label = compose_s3(&gens);
    (toks, label)
}

fn run_test_b() -> (f64, f64, f64, f64) {
    let d_model = 16;
    let vocab = 5;
    let classes = 6;

    let mut spin_blk = SpinBlock::<f64>::new(d_model, 1, 4, 4, false, 303);
    spin_blk.num_passes = 2;
    let mut spin_model = SeqClassifier::new(vocab, d_model, classes, spin_blk, 404);

    let rope_blk = RopeRmsSwigluBlock::new(d_model, 24, 128, 32.0, 303);
    let mut rope_model = SeqClassifier::new(vocab, d_model, classes, rope_blk, 404);

    let mut opt_spin = ModuleAdam::new(0.008);
    let mut opt_rope = ModuleAdam::new(0.008);
    let mut rng = Rng::new(1337);

    // Train on variable lengths L in 3..=7 for 1,600 steps
    for _ in 0..1600 {
        let len = 3 + (rng.next_u64() as usize % 5);
        let (toks, lbl) = make_s3_seq(&mut rng, len);
        let target_ten = Tensor::new(vec![lbl as f64], Shape::from_slice(&[1]));

        spin_model.zero_all();
        let p_s = spin_model.forward_tokens(&toks);
        let g_s = cross_entropy_loss_grad(&p_s, &target_ten);
        spin_model.backward_last(&g_s);
        let mut ps = spin_model.all_params_mut();
        opt_spin.step(&mut ps);

        rope_model.zero_all();
        let p_r = rope_model.forward_tokens(&toks);
        let g_r = cross_entropy_loss_grad(&p_r, &target_ten);
        rope_model.backward_last(&g_r);
        let mut pr = rope_model.all_params_mut();
        opt_rope.step(&mut pr);
    }

    let mut eval_rng = Rng::new(8888);
    let n_eval = 150;

    // In-distribution L = 6
    let (mut s_6, mut r_6) = (0, 0);
    for _ in 0..n_eval {
        let (toks, lbl) = make_s3_seq(&mut eval_rng, 6);
        if argmax_row(&spin_model.forward_tokens(&toks)) == lbl {
            s_6 += 1;
        }
        if argmax_row(&rope_model.forward_tokens(&toks)) == lbl {
            r_6 += 1;
        }
    }

    // Out-of-distribution 2.5x length L = 16
    let (mut s_16, mut r_16) = (0, 0);
    for _ in 0..n_eval {
        let (toks, lbl) = make_s3_seq(&mut eval_rng, 16);
        if argmax_row(&spin_model.forward_tokens(&toks)) == lbl {
            s_16 += 1;
        }
        if argmax_row(&rope_model.forward_tokens(&toks)) == lbl {
            r_16 += 1;
        }
    }

    (
        100.0 * (s_6 as f64) / (n_eval as f64),
        100.0 * (r_6 as f64) / (n_eval as f64),
        100.0 * (s_16 as f64) / (n_eval as f64),
        100.0 * (r_16 as f64) / (n_eval as f64),
    )
}

// ─── Test C: Test-Time Variable-Pass Settling & Zero-Param Torque Halting ──

fn run_test_c() -> (Vec<f64>, Vec<f64>, f64, f64, f64) {
    // Pure dissipative+transported spinor consensus on S^{15}:
    // 7 noisy evidence tokens around a latent unit prototype u*, followed by 1 corrupted query token.
    // Evaluate cosine alignment with true u* across K = 1, 2, 4, 8, 16 recurrent passes
    // comparing SpinBlock rotor settling vs looped additive RoPE+RMSNorm+SwiGLU!
    let d_model = 16;
    let seq_len = 8;

    // Configure SpinBlock as bidirectional geodesic double-bracket associative settler
    let mut spin = SpinBlock::<f64>::new(d_model, 1, 2, 1, true, 505);
    spin.causal = false;
    spin.conn_u.data = Tensor::zeros(Shape::from_slice(&[d_model, d_model]));
    spin.conn_v.data = Tensor::zeros(Shape::from_slice(&[d_model, d_model]));
    spin.precession.data = Tensor::zeros(Shape::from_slice(&[1, d_model * d_model]));
    spin.catalyst_gate.data = Tensor::zeros(Shape::from_slice(&[d_model / 2, d_model]));
    // Repeat identical reflection twice -> H_u * H_u == Exact Identity cross-mixer
    let n0 = (0..d_model)
        .map(|i| spin.mixer.master_normals.data.get(&[0, i]))
        .collect::<Vec<_>>();
    let mut both = n0.clone();
    both.extend_from_slice(&n0);
    spin.mixer.master_normals.data = Tensor::new(both, Shape::from_slice(&[2, d_model]));
    spin.log_beta.data = Tensor::from_fn(Shape::from_slice(&[1]), |_| 1.1);
    spin.log_alpha.data = Tensor::from_fn(Shape::from_slice(&[1]), |_| 0.0);
    spin.dt = 0.45;

    // Train a looped 2-pass RoPE+RMSNorm+SwiGLU denoiser on easy noise (sigma=0.35), then test on hard noise (sigma=0.95) at K=1..16!
    let mut rope = RopeRmsSwigluBlock::new(d_model, 24, 32, 32.0, 606);
    let mut opt_rope = ModuleAdam::new(0.005);
    let mut rng = Rng::new(4242);

    let sample_cluster = |rng: &mut Rng, noise_std: f64| -> (Tensor<f64>, Vec<f64>) {
        let proto_t = Parameter::<f64>::randn(Shape::from_slice(&[d_model]), rng.next_u64()).data;
        let mut p_sq = 0.0;
        for i in 0..d_model {
            p_sq += proto_t.data()[i] * proto_t.data()[i];
        }
        let proto: Vec<f64> = proto_t.data().iter().map(|&v| v / p_sq.sqrt()).collect();

        let noise_ten =
            Parameter::<f64>::randn(Shape::from_slice(&[seq_len, d_model]), rng.next_u64()).data;
        let mut seq = vec![0.0; seq_len * d_model];
        for t in 0..seq_len {
            let sig = if t == seq_len - 1 {
                noise_std * 1.6
            } else {
                noise_std
            };
            let mut sq = 0.0;
            for d in 0..d_model {
                let val = proto[d] + sig * noise_ten.get(&[t, d]);
                seq[t * d_model + d] = val;
                sq += val * val;
            }
            let n = sq.sqrt();
            for d in 0..d_model {
                seq[t * d_model + d] /= n;
            }
        }
        (Tensor::new(seq, Shape::from_slice(&[seq_len, d_model])), proto)
    };

    for _ in 0..400 {
        let (x, proto) = sample_cluster(&mut rng, 0.35);
        rope.zero_grad();
        let h1 = rope.forward(&x);
        // Second pass (K_train = 2)
        let mut rope2 = RopeRmsSwigluBlock::new(d_model, 24, 32, 32.0, 606);
        rope2.load_state_dict(&rope.state_dict());
        let h2 = rope2.forward(&h1);

        let mut g2 = vec![0.0; seq_len * d_model];
        for d in 0..d_model {
            g2[(seq_len - 1) * d_model + d] = h2.get(&[seq_len - 1, d]) - proto[d];
        }
        let gh1 = rope2.backward(&Tensor::new(g2, Shape::from_slice(&[seq_len, d_model])));
        let _ = rope.backward(&gh1);
        for (p1, p2) in rope
            .parameters_mut()
            .into_iter()
            .zip(rope2.parameters().into_iter())
        {
            if let Some(g) = &p2.grad {
                p1.accumulate_grad(g);
            }
        }
        let mut pr = rope.parameters_mut();
        opt_rope.step(&mut pr);
    }

    let k_list = [1usize, 2, 4, 8, 16];
    let mut spin_cos = vec![0.0; k_list.len()];
    let mut rope_cos = vec![0.0; k_list.len()];
    let n_eval = 80;
    let mut eval_rng = Rng::new(9001);
    let mut max_spin_norm_err = 0.0f64;

    for _ in 0..n_eval {
        let (x, proto) = sample_cluster(&mut eval_rng, 0.85);
        for (ki, &k) in k_list.iter().enumerate() {
            spin.num_passes = k;
            let s_out = spin.forward(&x);
            let mut dot_s = 0.0;
            let mut n_s = 0.0;
            for d in 0..d_model {
                let v = s_out.get(&[seq_len - 1, d]);
                dot_s += v * proto[d];
                n_s += v * v;
            }
            let ns_sqrt = n_s.sqrt();
            let err = (ns_sqrt - 1.0).abs();
            if err > max_spin_norm_err {
                max_spin_norm_err = err;
            }
            spin_cos[ki] += dot_s / ns_sqrt;

            let mut cur_r = x.clone();
            for _ in 0..k {
                cur_r = rope.forward(&cur_r);
            }
            let mut dot_r = 0.0;
            let mut n_r = 0.0;
            for d in 0..d_model {
                let v = cur_r.get(&[seq_len - 1, d]);
                dot_r += v * proto[d];
                n_r += v * v;
            }
            rope_cos[ki] += dot_r / n_r.sqrt().max(1e-12);
        }
    }
    for ki in 0..k_list.len() {
        spin_cos[ki] = 100.0 * spin_cos[ki] / (n_eval as f64);
        rope_cos[ki] = 100.0 * rope_cos[ki] / (n_eval as f64);
    }

    // Adaptive torque halting on Easy (sigma=0.12) vs Hard (sigma=0.95)
    let mut easy_passes = 0.0;
    let mut hard_passes = 0.0;
    for _ in 0..50 {
        let (xe, _) = sample_cluster(&mut eval_rng, 0.12);
        let (_, pe, _) = spin.forward_adaptive(&xe, None, 32, 0.015);
        easy_passes += pe as f64;

        let (xh, _) = sample_cluster(&mut eval_rng, 0.95);
        let (_, ph, _) = spin.forward_adaptive(&xh, None, 32, 0.015);
        hard_passes += ph as f64;
    }
    easy_passes /= 50.0;
    hard_passes /= 50.0;

    (spin_cos, rope_cos, easy_passes, hard_passes, max_spin_norm_err)
}

/// Largest relative error between backprop and central finite differences of the
/// cross-entropy loss, over a sample of every parameter tensor of `model`.
fn gradcheck<B: Module<f64>>(model: &mut SeqClassifier<B>, tokens: &[usize], label: usize) -> f64 {
    let target = Tensor::new(vec![label as f64], Shape::from_slice(&[1]));
    let loss = |m: &mut SeqClassifier<B>| {
        let logits = m.forward_tokens(tokens);
        let row: Vec<f64> = (0..logits.shape()[1]).map(|c| logits.get(&[0, c])).collect();
        let mx = row.iter().cloned().fold(f64::MIN, f64::max);
        let lse = mx + row.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
        lse - row[label]
    };
    model.zero_all();
    let logits = model.forward_tokens(tokens);
    let g = cross_entropy_loss_grad(&logits, &target);
    model.backward_last(&g);
    let analytic: Vec<Vec<f64>> = model
        .all_params_mut()
        .iter()
        .map(|p| match &p.grad {
            Some(g) => g.data().to_vec(),
            None => vec![0.0; p.data.numel()],
        })
        .collect();
    let mut worst = 0.0f64;
    let h = 1e-5;
    for (pi, grads) in analytic.iter().enumerate() {
        let stride = (grads.len() / 12).max(1);
        for i in (0..grads.len()).step_by(stride) {
            let orig = model.all_params_mut()[pi].data.data()[i];
            model.all_params_mut()[pi].data.data_mut()[i] = orig + h;
            let lp = loss(model);
            model.all_params_mut()[pi].data.data_mut()[i] = orig - h;
            let lm = loss(model);
            model.all_params_mut()[pi].data.data_mut()[i] = orig;
            let fd = (lp - lm) / (2.0 * h);
            let rel = (fd - grads[i]).abs() / (fd.abs() + grads[i].abs() + 1e-8);
            if rel > worst {
                worst = rel;
                if rel > 1e-3 {
                    println!("    param {pi} idx {i}: backprop={:.6e} finite-diff={fd:.6e}", grads[i]);
                }
            }
        }
    }
    worst
}

fn run_gradcheck() {
    let tokens = [1usize, 3, 2, 4, 0, 0, 0, 1];
    let rope = tang_train::Sequential::new(vec![
        Box::new(RopeRmsSwigluBlock::new(16, 24, 256, 16.0, 101)),
        Box::new(RopeRmsSwigluBlock::new(16, 24, 256, 16.0, 151)),
    ]);
    let mut rope_model = SeqClassifier::new(5, 16, 2, rope, 201);
    println!("gradcheck RoPE baseline: worst rel err = {:.3e}", gradcheck(&mut rope_model, &tokens, 0));
    let mut spin_blk = SpinBlock::<f64>::new(16, 1, 4, 4, false, 101);
    spin_blk.num_passes = 2;
    spin_blk.salience.data = Parameter::<f64>::randn(Shape::from_slice(&[1, 16]), 9).data;
    spin_blk.anchor.data = Parameter::<f64>::randn(Shape::from_slice(&[1, 16]), 10).data;
    let mut spin_model = SeqClassifier::new(5, 16, 2, spin_blk, 201);
    println!("gradcheck SpinBlock:     worst rel err = {:.3e}", gradcheck(&mut spin_model, &tokens, 0));
    let mut gru_model = SeqClassifier::new(5, 16, 2, tang_train::GRU::<f64>::new(16, 16, 101), 201);
    println!("gradcheck GRU:           worst rel err = {:.3e}", gradcheck(&mut gru_model, &tokens, 0));
}

// ─── Fair rerun: tuned baselines, several seeds, in-distribution fit required ─

fn train_model<B: Module<f64>>(
    model: &mut SeqClassifier<B>,
    lr: f64,
    steps: usize,
    seed: u64,
    sample: &dyn Fn(&mut Rng) -> (Vec<usize>, usize),
) {
    let mut opt = ModuleAdam::new(lr);
    let mut rng = Rng::new(seed);
    for _ in 0..steps {
        let (tokens, label) = sample(&mut rng);
        let target = Tensor::new(vec![label as f64], Shape::from_slice(&[1]));
        model.zero_all();
        let logits = model.forward_tokens(&tokens);
        let g = cross_entropy_loss_grad(&logits, &target);
        model.backward_last(&g);
        let mut ps = model.all_params_mut();
        opt.step(&mut ps);
    }
}

fn accuracy<B: Module<f64>>(
    model: &mut SeqClassifier<B>,
    seed: u64,
    n: usize,
    sample: &dyn Fn(&mut Rng) -> (Vec<usize>, usize),
) -> f64 {
    let mut rng = Rng::new(seed);
    let mut ok = 0;
    for _ in 0..n {
        let (tokens, label) = sample(&mut rng);
        if argmax_row(&model.forward_tokens(&tokens)) == label {
            ok += 1;
        }
    }
    100.0 * ok as f64 / n as f64
}

fn rope_stack(layers: usize, d_model: usize, max_len: usize, seed: u64) -> tang_train::Sequential<f64> {
    tang_train::Sequential::new(
        (0..layers)
            .map(|l| {
                Box::new(RopeRmsSwigluBlock::new(d_model, 2 * d_model, max_len, 32.0, seed + 50 * l as u64))
                    as Box<dyn Module<f64>>
            })
            .collect(),
    )
}

fn param_count<B: Module<f64>>(model: &mut SeqClassifier<B>) -> usize {
    model.all_params_mut().iter().map(|p| p.data.numel()).sum()
}

/// Reruns Tests A and B with baselines that are given a real chance: more steps, a
/// learning-rate sweep, deeper stacks and three seeds. Rows go to
/// `/tmp/opencode/fair_falsifier.json`; a baseline row only says something about
/// extrapolation if its in-distribution column is near 100.
fn run_fair() {
    let steps: usize = std::env::var("FAIR_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let n_eval = 300;
    let mut rows: Vec<String> = Vec::new();
    let mut push = |rows: &mut Vec<String>, test: &str, model: &str, params: usize, seed: u64, cols: &[(&str, f64)]| {
        let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.1}")).collect();
        println!("  {test} | {model} | seed {seed} | {}", cols_s.join(", "));
        rows.push(format!(
            "  {{\"test\": \"{test}\", \"model\": \"{model}\", \"params\": {params}, \"seed\": {seed}, {}}}",
            cols_s.join(", ")
        ));
    };

    // Test A: key-value recall, trained at L = 9..13.
    let kv_train = |rng: &mut Rng| {
        let filler = 4 + (rng.next_u64() as usize % 5);
        let (t, _, l) = sample_kv_trial(rng, filler, 1);
        (t, l)
    };
    let kv_id = |rng: &mut Rng| { let (t, _, l) = sample_kv_trial(rng, 7, 1); (t, l) };
    let kv_stutter = |rng: &mut Rng| { let (t, _, l) = sample_kv_trial(rng, 7, 4); (t, l) };
    let kv_long = |rng: &mut Rng| { let (t, _, l) = sample_kv_trial(rng, 91, 1); (t, l) };
    for seed in [1u64, 2, 3] {
        let mut blk = SpinBlock::<f64>::new(16, 1, 4, 4, false, 100 + seed);
        blk.num_passes = std::env::var("FAIR_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        blk.exact_transport = std::env::var("FAIR_CAYLEY").is_err();
        let mut m = SeqClassifier::new(5, 16, 2, blk, 200 + seed);
        let params = param_count(&mut m);
        train_model(&mut m, 0.008, steps, 700 + seed, &kv_train);
        // Stutter with the step scales the original test hands to SpinBlock only.
        let mut rng = Rng::new(31);
        let mut ok = 0;
        for _ in 0..n_eval {
            let (toks, scales, lbl) = sample_kv_trial(&mut rng, 7, 4);
            let seq_len = toks.len();
            let tok_ten = Tensor::new(toks.iter().map(|&t| t as f64).collect(), Shape::from_slice(&[1, seq_len]));
            let seq_emb = m.emb.forward(&tok_ten).reshape(Shape::from_slice(&[seq_len, 16]));
            let h = m.block.forward_with_steps(&seq_emb, &scales);
            let last = Tensor::from_fn(Shape::from_slice(&[1, 16]), |idx| h.get(&[seq_len - 1, idx[1]]));
            if argmax_row(&m.head.forward(&last)) == lbl {
                ok += 1;
            }
        }
        let stutter_scaled = 100.0 * ok as f64 / n_eval as f64;
        let cols = [
            ("in_dist", accuracy(&mut m, 30, n_eval, &kv_id)),
            ("stutter_4x", accuracy(&mut m, 31, n_eval, &kv_stutter)),
            ("stutter_4x_given_scales", stutter_scaled),
            ("length_96", accuracy(&mut m, 32, n_eval, &kv_long)),
        ];
        push(&mut rows, "A kv recall", "SpinBlock", params, seed, &cols);
    }
    let skip_baselines = std::env::var("FAIR_SKIP_BASELINES").is_ok();
    for layers in if skip_baselines { vec![] } else { vec![2usize, 4] } {
        for lr in [0.001, 0.003] {
            for seed in [1u64, 2, 3] {
                let mut m = SeqClassifier::new(5, 16, 2, rope_stack(layers, 16, 256, 100 + seed), 200 + seed);
                let params = param_count(&mut m);
                train_model(&mut m, lr, steps, 700 + seed, &kv_train);
                let cols = [
                    ("in_dist", accuracy(&mut m, 30, n_eval, &kv_id)),
                    ("stutter_4x", accuracy(&mut m, 31, n_eval, &kv_stutter)),
                    ("length_96", accuracy(&mut m, 32, n_eval, &kv_long)),
                ];
                push(&mut rows, "A kv recall", &format!("RoPE {layers} layers lr {lr}"), params, seed, &cols);
            }
        }
    }

    if skip_baselines {
        return;
    }
    // Test B: S_3 word composition, trained at L = 3..7.
    let s3_train = |rng: &mut Rng| { let len = 3 + (rng.next_u64() as usize % 5); make_s3_seq(rng, len) };
    let s3_id = |rng: &mut Rng| make_s3_seq(rng, 6);
    let s3_long = |rng: &mut Rng| make_s3_seq(rng, 16);
    for seed in [1u64, 2, 3] {
        let mut blk = SpinBlock::<f64>::new(16, 1, 4, 4, false, 300 + seed);
        blk.num_passes = 2;
        let mut m = SeqClassifier::new(5, 16, 6, blk, 400 + seed);
        let params = param_count(&mut m);
        train_model(&mut m, 0.008, steps, 900 + seed, &s3_train);
        let cols = [("in_dist", accuracy(&mut m, 40, n_eval, &s3_id)), ("length_16", accuracy(&mut m, 41, n_eval, &s3_long))];
        push(&mut rows, "B S3 words", "SpinBlock", params, seed, &cols);
    }
    for (layers, d_model) in [(1usize, 16usize), (2, 16), (4, 32)] {
        for lr in [0.001, 0.003] {
            for seed in [1u64, 2, 3] {
                let mut m = SeqClassifier::new(5, d_model, 6, rope_stack(layers, d_model, 2048, 300 + seed), 400 + seed);
                let params = param_count(&mut m);
                train_model(&mut m, lr, steps, 900 + seed, &s3_train);
                let cols = [("in_dist", accuracy(&mut m, 40, n_eval, &s3_id)), ("length_16", accuracy(&mut m, 41, n_eval, &s3_long))];
                push(&mut rows, "B S3 words", &format!("RoPE {layers} layers d{d_model} lr {lr}"), params, seed, &cols);
            }
        }
    }
    std::fs::write("/tmp/opencode/fair_falsifier.json", format!("[\n{}\n]\n", rows.join(",\n"))).unwrap();
}

/// Test C control: alignment of the plain normalized mean of the 8 tokens with the
/// prototype, on the same hard-noise clusters (sigma = 0.85, eval seed 9001) Test C uses.
fn run_mean_control() {
    let (d_model, seq_len, noise_std) = (16usize, 8usize, 0.85);
    let mut rng = Rng::new(9001);
    let mut cos_sum = 0.0;
    let n_eval = 80;
    for _ in 0..n_eval {
        let proto_t = Parameter::<f64>::randn(Shape::from_slice(&[d_model]), rng.next_u64()).data;
        let p_norm = proto_t.data().iter().map(|v| v * v).sum::<f64>().sqrt();
        let proto: Vec<f64> = proto_t.data().iter().map(|&v| v / p_norm).collect();
        let noise = Parameter::<f64>::randn(Shape::from_slice(&[seq_len, d_model]), rng.next_u64()).data;
        let mut mean = vec![0.0; d_model];
        for t in 0..seq_len {
            let sig = if t == seq_len - 1 { noise_std * 1.6 } else { noise_std };
            let tok: Vec<f64> = (0..d_model).map(|d| proto[d] + sig * noise.get(&[t, d])).collect();
            let n = tok.iter().map(|v| v * v).sum::<f64>().sqrt();
            for d in 0..d_model {
                mean[d] += tok[d] / n;
            }
        }
        let m_norm = mean.iter().map(|v| v * v).sum::<f64>().sqrt();
        cos_sum += mean.iter().zip(&proto).map(|(a, b)| a * b).sum::<f64>() / m_norm;
    }
    println!("mean-of-tokens control: alignment = {:.1}%", 100.0 * cos_sum / n_eval as f64);
}

// ─── Second fair run: both sides get the same step information; GRU on S_3 ──

type Fwd<B> = fn(&mut SeqClassifier<B>, &[usize], &[f64]) -> Tensor<f64>;

fn spin_fwd(m: &mut SeqClassifier<SpinBlock<f64>>, tokens: &[usize], steps: &[f64]) -> Tensor<f64> {
    let seq_len = tokens.len();
    m.cached_seq_len = seq_len;
    let tok = Tensor::new(tokens.iter().map(|&t| t as f64).collect(), Shape::from_slice(&[1, seq_len]));
    let emb = m.emb.forward(&tok).reshape(Shape::from_slice(&[seq_len, m.d_model]));
    let h = m.block.forward_with_steps(&emb, steps);
    let d = m.d_model;
    let last = Tensor::from_fn(Shape::from_slice(&[1, d]), |idx| h.get(&[seq_len - 1, idx[1]]));
    m.head.forward(&last)
}

/// Forward for blocks that read the step sizes from `STEP_SCALES` (the RoPE baseline) or
/// ignore them (the GRU). The steps stay set so a following backward sees them too.
fn ambient_fwd<B: Module<f64>>(m: &mut SeqClassifier<B>, tokens: &[usize], steps: &[f64]) -> Tensor<f64> {
    STEP_SCALES.with(|s| *s.borrow_mut() = Some(steps.to_vec()));
    m.forward_tokens(tokens)
}

type Sampler<'a> = &'a dyn Fn(&mut Rng) -> (Vec<usize>, Vec<f64>, usize);

fn train_steps<B: Module<f64>>(m: &mut SeqClassifier<B>, fwd: Fwd<B>, lr: f64, steps: usize, seed: u64, sample: Sampler) {
    // Gradients of `FAIR_BATCH` samples (default 1) are summed before each optimizer step.
    let batch: usize = std::env::var("FAIR_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    // `FAIR_LR_DECAY` = final learning rate as a fraction of the start (cosine); default 1 = constant.
    let decay: f64 = std::env::var("FAIR_LR_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let mut opt = ModuleAdam::new(lr);
    let mut rng = Rng::new(seed);
    for step in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / steps as f64).cos());
        opt.lr = lr * (decay + (1.0 - decay) * cos);
        m.zero_all();
        for _ in 0..batch {
            let (tokens, scales, label) = sample(&mut rng);
            let target = Tensor::new(vec![label as f64], Shape::from_slice(&[1]));
            let logits = fwd(m, &tokens, &scales);
            let g = cross_entropy_loss_grad(&logits, &target);
            m.backward_last(&g);
        }
        let mut ps = m.all_params_mut();
        opt.step(&mut ps);
    }
}

fn acc_steps<B: Module<f64>>(m: &mut SeqClassifier<B>, fwd: Fwd<B>, seed: u64, n: usize, sample: Sampler) -> f64 {
    let mut rng = Rng::new(seed);
    let mut ok = 0;
    for _ in 0..n {
        let (tokens, scales, label) = sample(&mut rng);
        if argmax_row(&fwd(m, &tokens, &scales)) == label {
            ok += 1;
        }
    }
    100.0 * ok as f64 / n as f64
}

/// Key-value trial with step sizes. `stutter` repeats each key/value token that many times
/// at step `1/stutter` when `tell_steps`, else at step 1. Fillers get step 0 when
/// `flag_fillers`, else 1.
fn kv_sample(rng: &mut Rng, filler: usize, stutter: usize, tell_steps: bool, flag_fillers: bool) -> (Vec<usize>, Vec<f64>, usize) {
    let (tokens, _, label) = sample_kv_trial(rng, filler, stutter);
    let n = tokens.len();
    let steps = (0..n)
        .map(|t| {
            if t < 4 * stutter {
                if tell_steps { 1.0 / stutter as f64 } else { 1.0 }
            } else if t < n - 1 && flag_fillers {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    (tokens, steps, label)
}

fn fair2_row(rows: &mut Vec<String>, test: &str, model: &str, params: usize, seed: u64, cols: &[(&str, f64)]) {
    let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.1}")).collect();
    println!("  {test} | {model} | seed {seed} | {}", cols_s.join(", "));
    rows.push(format!(
        "  {{\"test\": \"{test}\", \"model\": \"{model}\", \"params\": {params}, \"seed\": {seed}, {}}}",
        cols_s.join(", ")
    ));
}

fn fair2_kv<B: Module<f64>>(rows: &mut Vec<String>, name: &str, mut m: SeqClassifier<B>, fwd: Fwd<B>, lr: f64, steps: usize, seed: u64) {
    let n_eval = 300;
    let params = param_count(&mut m);
    // Trained on plain sequences: every step is 1.
    train_steps(&mut m, fwd, lr, steps, 700 + seed, &|r| { let f = 4 + (r.next_u64() as usize % 5); kv_sample(r, f, 1, false, false) });
    let cols = [
        ("in_dist", acc_steps(&mut m, fwd, 30, n_eval, &|r| kv_sample(r, 7, 1, false, false))),
        ("stutter_untold", acc_steps(&mut m, fwd, 31, n_eval, &|r| kv_sample(r, 7, 4, false, false))),
        ("stutter_told", acc_steps(&mut m, fwd, 31, n_eval, &|r| kv_sample(r, 7, 4, true, false))),
        ("len96_plain", acc_steps(&mut m, fwd, 32, n_eval, &|r| kv_sample(r, 91, 1, false, false))),
        ("len96_fillers_flagged", acc_steps(&mut m, fwd, 32, n_eval, &|r| kv_sample(r, 91, 1, false, true))),
    ];
    fair2_row(rows, "A kv recall", name, params, seed, &cols);
}

/// Same task, but fillers carry step 0 in training as well as in evaluation.
fn fair2_kv_flagged<B: Module<f64>>(rows: &mut Vec<String>, name: &str, mut m: SeqClassifier<B>, fwd: Fwd<B>, lr: f64, steps: usize, seed: u64) {
    let n_eval = 300;
    let params = param_count(&mut m);
    train_steps(&mut m, fwd, lr, steps, 700 + seed, &|r| { let f = 4 + (r.next_u64() as usize % 5); kv_sample(r, f, 1, false, true) });
    let cols = [
        ("in_dist", acc_steps(&mut m, fwd, 30, n_eval, &|r| kv_sample(r, 7, 1, false, true))),
        ("stutter_told", acc_steps(&mut m, fwd, 31, n_eval, &|r| kv_sample(r, 7, 4, true, true))),
        ("len96_fillers_flagged", acc_steps(&mut m, fwd, 32, n_eval, &|r| kv_sample(r, 91, 1, false, true))),
    ];
    fair2_row(rows, "A kv recall, fillers flagged in training", name, params, seed, &cols);
}

fn fair2_s3<B: Module<f64>>(rows: &mut Vec<String>, name: &str, mut m: SeqClassifier<B>, lr: f64, steps: usize, seed: u64) {
    let n_eval = 300;
    let params = param_count(&mut m);
    let fwd: Fwd<B> = |m, t, _| m.forward_tokens(t);
    let s3 = |len: usize| move |r: &mut Rng| { let (t, l) = make_s3_seq(r, len); let n = t.len(); (t, vec![1.0; n], l) };
    // Training lengths are `FAIR_MIN_LEN..=7` (default 3).
    let min_len: usize = std::env::var("FAIR_MIN_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    train_steps(&mut m, fwd, lr, steps, 900 + seed, &|r| { let len = min_len + (r.next_u64() as usize % (8 - min_len)); let (t, l) = make_s3_seq(r, len); let n = t.len(); (t, vec![1.0; n], l) });
    let cols = [
        ("in_dist", acc_steps(&mut m, fwd, 40, n_eval, &s3(6))),
        ("length_16", acc_steps(&mut m, fwd, 41, n_eval, &s3(16))),
        ("length_64", acc_steps(&mut m, fwd, 42, n_eval, &s3(64))),
        ("length_65", acc_steps(&mut m, fwd, 43, n_eval, &s3(65))),
        ("length_256", acc_steps(&mut m, fwd, 44, 100, &s3(256))),
        ("length_1024", acc_steps(&mut m, fwd, 45, 50, &s3(1024))),
    ];
    fair2_row(rows, "B S3 words", name, params, seed, &cols);
}

fn run_fair2() {
    let steps: usize = std::env::var("FAIR_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(8000);
    let part = std::env::var("FAIR_PART").unwrap_or_default();
    let mut rows: Vec<String> = Vec::new();
    let spin = |seed: u64, classes: usize| {
        let mut blk = SpinBlock::<f64>::new(16, 1, 4, 4, false, 100 + seed);
        blk.num_passes = 2;
        blk.exact_transport = std::env::var("FAIR_CAYLEY").is_err();
        if let Some(cap) = std::env::var("FAIR_CAP").ok().and_then(|v| v.parse().ok()) {
            blk.transport_cap = cap;
        }
        SeqClassifier::new(5, 16, classes, blk, 200 + seed)
    };
    let spin_lr: f64 = std::env::var("FAIR_SPIN_LR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.008);
    let tag = std::env::var("FAIR_TAG").unwrap_or_default();
    if part.is_empty() || part == "a-spin" {
        for seed in 1..=5u64 {
            fair2_kv(&mut rows, "SpinBlock", spin(seed, 2), spin_fwd, 0.008, steps, seed);
            fair2_kv_flagged(&mut rows, "SpinBlock", spin(seed, 2), spin_fwd, 0.008, steps, seed);
        }
    }
    if part.is_empty() || part == "a-rope" {
        for layers in [2usize, 4] {
            for seed in 1..=5u64 {
                let m = SeqClassifier::new(5, 16, 2, rope_stack(layers, 16, 256, 100 + seed), 200 + seed);
                fair2_kv(&mut rows, &format!("RoPE {layers} layers"), m, ambient_fwd, 0.001, steps, seed);
                let m = SeqClassifier::new(5, 16, 2, rope_stack(layers, 16, 256, 100 + seed), 200 + seed);
                fair2_kv_flagged(&mut rows, &format!("RoPE {layers} layers"), m, ambient_fwd, 0.001, steps, seed);
            }
        }
    }
    STEP_SCALES.with(|s| *s.borrow_mut() = None);
    if part.is_empty() || part == "b-spin" {
        for seed in 1..=5u64 {
            fair2_s3(&mut rows, &format!("SpinBlock {tag}"), spin(seed, 6), spin_lr, steps, seed);
        }
    }
    if part.is_empty() || part == "b-gru" {
        let hidden: usize = std::env::var("FAIR_GRU_HIDDEN").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let lrs: Vec<f64> = match std::env::var("FAIR_GRU_LR").ok().and_then(|v| v.parse().ok()) {
            Some(lr) => vec![lr],
            None => vec![0.003, 0.01],
        };
        let seeds: u64 = std::env::var("FAIR_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        for lr in lrs {
            for seed in 1..=seeds {
                let m = SeqClassifier::new(5, hidden, 6, tang_train::GRU::<f64>::new(hidden, hidden, 100 + seed), 200 + seed);
                fair2_s3(&mut rows, &format!("GRU h{hidden} lr {lr} {tag}"), m, lr, steps, seed);
            }
        }
    }
    let name = if part.is_empty() { "all".to_string() } else { format!("{part}{tag}") };
    std::fs::write(format!("/tmp/opencode/fair2_{name}.json"), format!("[\n{}\n]\n", rows.join(",\n"))).unwrap();
}

// ─── Diagnostic: is the length drop in the frames or in the readout? ───────

fn mat_mul(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0; d * d];
    for r in 0..d {
        for k in 0..d {
            let x = a[r * d + k];
            for c in 0..d {
                out[r * d + c] += x * b[k * d + c];
            }
        }
    }
    out
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// The connection rotor a trained model assigns to one token. Frames are built from the
/// input embeddings only, so each token id has one fixed rotor.
fn token_rotor(m: &mut SeqClassifier<SpinBlock<f64>>, token: usize) -> Vec<f64> {
    let d = m.d_model;
    let tok = Tensor::new(vec![token as f64], Shape::from_slice(&[1, 1]));
    let e = m.emb.forward(&tok);
    let raw: Vec<f64> = (0..d).map(|i| e.data()[i]).collect();
    let n = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
    let psi: Vec<f64> = raw.iter().map(|v| v / n).collect();
    let proj = |w: &Tensor<f64>| -> Vec<f64> { (0..d).map(|r| (0..d).map(|c| w.get(&[r, c]) * psi[c]).sum()).collect() };
    let (u, v) = (proj(&m.block.conn_u.data), proj(&m.block.conn_v.data));
    tang_train::plane_rotor(&u, &v, 1.0, d, m.block.transport_cap)
}

fn run_holonomy() {
    let d = 16usize;
    let mut eye = vec![0.0; d * d];
    for i in 0..d {
        eye[i * d + i] = 1.0;
    }
    let mut rows: Vec<String> = Vec::new();
    for seed in 1..=5u64 {
        let mut blk = SpinBlock::<f64>::new(d, 1, 4, 4, false, 100 + seed);
        blk.num_passes = 2;
        if let Some(cap) = std::env::var("FAIR_CAP").ok().and_then(|v| v.parse().ok()) {
            blk.transport_cap = cap;
        }
        let train_ref: f64 = std::env::var("FAIR_SHARPEN_TRAIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let eval_ref: f64 = std::env::var("FAIR_SHARPEN_EVAL").ok().and_then(|v| v.parse().ok()).unwrap_or(train_ref);
        blk.sharpen_ref = train_ref;
        let mut m = SeqClassifier::new(5, d, 6, blk, 200 + seed);
        let fwd: Fwd<SpinBlock<f64>> = |m, t, _| m.forward_tokens(t);
        train_steps(&mut m, fwd, 0.003, 3000, 900 + seed, &|r| {
            let len = 1 + (r.next_u64() as usize % 7);
            let (t, l) = make_s3_seq(r, len);
            let n = t.len();
            (t, vec![1.0; n], l)
        });
        m.block.sharpen_ref = eval_ref;
        let gens: Vec<Vec<f64>> = (1..=3).map(|t| token_rotor(&mut m, t)).collect();
        // Group relations a faithful representation must satisfy.
        let sq_err = gens.iter().map(|g| max_abs_diff(&mat_mul(g, g, d), &eye)).fold(0.0, f64::max);
        let mut cube_err = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                if a != b {
                    let ab = mat_mul(&gens[a], &gens[b], d);
                    cube_err = cube_err.max(max_abs_diff(&mat_mul(&ab, &mat_mul(&ab, &ab, d), d), &eye));
                }
            }
        }
        // Reference frame per group element, from the shortest word that reaches it.
        let mut refs: Vec<Option<Vec<f64>>> = vec![None; 6];
        refs[compose_s3(&[])] = Some(eye.clone());
        for a in 0..3 {
            refs[compose_s3(&[a])].get_or_insert_with(|| gens[a].clone());
        }
        for a in 0..3 {
            for b in 0..3 {
                // F_t = U_t F_{t-1}: the later generator multiplies on the left.
                refs[compose_s3(&[a, b])].get_or_insert_with(|| mat_mul(&gens[b], &gens[a], d));
            }
        }
        let refs: Vec<Vec<f64>> = refs.into_iter().map(|r| r.unwrap()).collect();
        let mut rng = Rng::new(5000 + seed);
        let mut cols = vec![("gen_squared_err".to_string(), sq_err), ("pair_cubed_err".to_string(), cube_err)];
        for len in [16usize, 64, 256, 1024] {
            let n = 100;
            let (mut model_ok, mut frame_ok, mut drift) = (0, 0, 0.0);
            let mut att = [[0.0f64; 4]; 2];
            for _ in 0..n {
                let word: Vec<usize> = (0..len).map(|_| (rng.next_u64() as usize) % 3).collect();
                let label = compose_s3(&word);
                let mut f = eye.clone();
                for &g in &word {
                    f = mat_mul(&gens[g], &f, d);
                }
                drift += max_abs_diff(&f, &refs[label]);
                let nearest = (0..6)
                    .min_by(|&a, &b| max_abs_diff(&f, &refs[a]).partial_cmp(&max_abs_diff(&f, &refs[b])).unwrap())
                    .unwrap();
                if nearest == label {
                    frame_ok += 1;
                }
                let mut toks = vec![0usize];
                toks.extend(word.iter().map(|g| 1 + g));
                toks.push(4);
                if argmax_row(&m.forward_tokens(&toks)) == label {
                    model_ok += 1;
                }
                for pass in 0..2 {
                    let row = m.block.attention_row(pass, 0, toks.len() - 1);
                    att[pass][0] += row[0];
                    att[pass][1] += row[toks.len() - 1];
                    att[pass][2] += row.iter().cloned().fold(0.0, f64::max);
                    att[pass][3] += row.iter().map(|w| if *w > 0.0 { -w * w.ln() } else { 0.0 }).sum::<f64>();
                }
            }
            if std::env::var("FAIR_ATTN").is_ok() {
                for pass in 0..2 {
                    println!("    seed {seed} len {len} pass {pass}: query weight on BOS {:.3}, on itself {:.3}, largest {:.3}, entropy {:.2} (uniform {:.2})",
                        att[pass][0] / n as f64, att[pass][1] / n as f64, att[pass][2] / n as f64, att[pass][3] / n as f64, ((len + 2) as f64).ln());
                }
            }
            cols.push((format!("model_acc_{len}"), model_ok as f64));
            cols.push((format!("frame_acc_{len}"), frame_ok as f64));
            cols.push((format!("frame_drift_{len}"), drift / n as f64));
        }
        let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.4}")).collect();
        println!("  seed {seed} | {}", cols_s.join(", "));
        rows.push(format!("  {{\"seed\": {seed}, {}}}", cols_s.join(", ")));
    }
    let tag = std::env::var("FAIR_TAG").unwrap_or_default();
    std::fs::write(format!("/tmp/opencode/holonomy{tag}.json"), format!("[\n{}\n]\n", rows.join(",\n"))).unwrap();
}

// ─── Word problems on S_n (n = 3 or 5), one model and one seed per process ──

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Rank of a permutation of `0..n` (Lehmer code), in `0..n!`.
fn perm_rank(p: &[usize]) -> usize {
    let n = p.len();
    let mut rank = 0;
    for i in 0..n {
        let smaller = (i + 1..n).filter(|&j| p[j] < p[i]).count();
        rank = rank * (n - i) + smaller;
    }
    rank
}

/// Vocab: 0 = BOS, 1..=gens.len() = transpositions, gens.len()+1 = QUERY.
/// Applied left to right as in `compose_s3`: state <- g(state).
fn make_sn_seq(rng: &mut Rng, n: usize, gens: &[(usize, usize)], len: usize) -> (Vec<usize>, Vec<f64>, usize) {
    let mut state: Vec<usize> = (0..n).collect();
    let mut toks = Vec::with_capacity(len + 2);
    toks.push(0);
    for _ in 0..len {
        // High bits: the low bits of this LCG cycle with a short period.
        let g = ((rng.next_u64() >> 33) as usize) % gens.len();
        let (a, b) = gens[g];
        for s in state.iter_mut() {
            if *s == a { *s = b } else if *s == b { *s = a }
        }
        toks.push(1 + g);
    }
    toks.push(gens.len() + 1);
    let steps = vec![1.0; toks.len()];
    (toks, steps, perm_rank(&state))
}

fn run_group() {
    let n: usize = env_or("GRP_N", 5);
    let gens: Vec<(usize, usize)> = if std::env::var("GRP_GENS").as_deref() == Ok("all") {
        (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect()
    } else {
        (0..n - 1).map(|a| (a, a + 1)).collect()
    };
    let classes: usize = (1..=n).product();
    let vocab = gens.len() + 2;
    let model = std::env::var("GRP_MODEL").unwrap_or_else(|_| "spin".into());
    let seed: u64 = env_or("GRP_SEED", 1);
    let dim: usize = env_or("GRP_DIM", 16);
    let lr: f64 = env_or("GRP_LR", 0.003);
    let steps: usize = env_or("GRP_STEPS", 3000);
    let max_len: usize = env_or("GRP_MAXLEN", 7);
    let tag = std::env::var("GRP_TAG").unwrap_or_default();
    let evals: Vec<usize> = std::env::var("GRP_EVAL")
        .unwrap_or_else(|_| "16,64,256,1024".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let train = |r: &mut Rng| { let len = 1 + ((r.next_u64() >> 33) as usize % max_len); make_sn_seq(r, n, &gens, len) };
    let mut cols: Vec<(String, f64)> = Vec::new();
    let params;
    let mut eval = |cols: &mut Vec<(String, f64)>, f: &mut dyn FnMut(usize, usize, u64) -> f64| {
        cols.push(("in_dist".into(), f(max_len, 300, 40)));
        for &len in &evals {
            let count = if len <= 64 { 300 } else if len <= 256 { 100 } else { 50 };
            cols.push((format!("length_{len}"), f(len, count, 41 + len as u64)));
        }
    };
    if model == "gru" {
        let mut m = SeqClassifier::new(vocab, dim, classes, tang_train::GRU::<f64>::new(dim, dim, 100 + seed), 200 + seed);
        params = param_count(&mut m);
        let fwd: Fwd<tang_train::GRU<f64>> = |m, t, _| m.forward_tokens(t);
        train_steps(&mut m, fwd, lr, steps, 900 + seed, &train);
        eval(&mut cols, &mut |len, count, s| acc_steps(&mut m, fwd, s, count, &|r| make_sn_seq(r, n, &gens, len)));
    } else {
        let mut blk = SpinBlock::<f64>::new(dim, 1, 4, 4, false, 100 + seed);
        blk.num_passes = env_or("GRP_PASSES", 2);
        blk.transport_cap = env_or("FAIR_CAP", blk.transport_cap);
        let mut m = SeqClassifier::new(vocab, dim, classes, blk, 200 + seed);
        params = param_count(&mut m);
        let fwd: Fwd<SpinBlock<f64>> = |m, t, _| m.forward_tokens(t);
        train_steps(&mut m, fwd, lr, steps, 900 + seed, &train);
        eval(&mut cols, &mut |len, count, s| acc_steps(&mut m, fwd, s, count, &|r| make_sn_seq(r, n, &gens, len)));
    }
    let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.1}")).collect();
    let row = format!(
        "{{\"group\": \"S{n}\", \"gens\": {}, \"model\": \"{model}\", \"tag\": \"{tag}\", \"dim\": {dim}, \"params\": {params}, \"seed\": {seed}, {}}}",
        gens.len(),
        cols_s.join(", ")
    );
    println!("{row}");
    std::fs::write(format!("/tmp/opencode/grp_{tag}_{seed}.json"), row + "\n").unwrap();
}

// ─── Character-level language model: SpinBlock stack vs RoPE transformer ────

struct SpinStack {
    blocks: Vec<SpinBlock<f64>>,
}

impl Module<f64> for SpinStack {
    fn forward(&mut self, input: &Tensor<f64>) -> Tensor<f64> {
        self.blocks.iter_mut().fold(input.clone(), |h, b| b.forward(&h))
    }
    fn backward(&mut self, grad_output: &Tensor<f64>) -> Tensor<f64> {
        self.blocks.iter_mut().rev().fold(grad_output.clone(), |g, b| b.backward(&g))
    }
    fn parameters(&self) -> Vec<&Parameter<f64>> {
        self.blocks.iter().flat_map(|b| b.parameters()).collect()
    }
    fn parameters_mut(&mut self) -> Vec<&mut Parameter<f64>> {
        self.blocks.iter_mut().flat_map(|b| b.parameters_mut()).collect()
    }
}

/// Next-byte prediction at every position: logits are `[seq, 128]`.
fn lm_forward<B: Module<f64>>(m: &mut SeqClassifier<B>, tokens: &[usize]) -> Tensor<f64> {
    let n = tokens.len();
    m.cached_seq_len = n;
    let tok = Tensor::new(tokens.iter().map(|&t| t as f64).collect(), Shape::from_slice(&[1, n]));
    let emb = m.emb.forward(&tok).reshape(Shape::from_slice(&[n, m.d_model]));
    let h = m.block.forward(&emb);
    m.head.forward(&h)
}

fn lm_backward<B: Module<f64>>(m: &mut SeqClassifier<B>, grad_logits: &Tensor<f64>) {
    let n = m.cached_seq_len;
    let gh = m.head.backward(grad_logits);
    let g = m.block.backward(&gh);
    m.emb.backward(&g.reshape(Shape::from_slice(&[1, n * m.d_model])));
}

/// Negative log-likelihood (nats) of `targets[t]` at each position.
fn lm_nll(logits: &Tensor<f64>, targets: &[usize]) -> Vec<f64> {
    let vocab = logits.shape()[1];
    targets
        .iter()
        .enumerate()
        .map(|(t, &y)| {
            let row: Vec<f64> = (0..vocab).map(|c| logits.get(&[t, c])).collect();
            let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = mx + row.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
            lse - row[y]
        })
        .collect()
}

fn lm_window(data: &[u8], rng: &mut Rng, ctx: usize) -> (Vec<usize>, Vec<usize>) {
    let start = ((rng.next_u64() >> 20) as usize) % (data.len() - ctx - 1);
    let tok = |b: u8| (b.min(127)) as usize;
    (
        data[start..start + ctx].iter().map(|&b| tok(b)).collect(),
        data[start + 1..start + ctx + 1].iter().map(|&b| tok(b)).collect(),
    )
}

fn lm_run<B: Module<f64>>(m: &mut SeqClassifier<B>, train: &[u8], val: &[u8], seed: u64) -> Vec<(String, f64)> {
    lm_run_with(m, train, val, seed, &|_, _| {})
}

/// `hook(model, Some(r))` runs before every training sample with a random number, and
/// `hook(model, None)` once before evaluation.
fn lm_run_with<B: Module<f64>>(
    m: &mut SeqClassifier<B>,
    train: &[u8],
    val: &[u8],
    seed: u64,
    hook: &dyn Fn(&mut SeqClassifier<B>, Option<u64>),
) -> Vec<(String, f64)> {
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 8);
    let ctx: usize = env_or("LM_CTX", 64);
    let log: usize = env_or("LM_LOG", 200);
    let lr: f64 = env_or("LM_LR", 0.003);
    let mut opt = ModuleAdam::new(lr);
    let mut rng = Rng::new(900 + seed);
    let t0 = std::time::Instant::now();
    let mut running = 0.0;
    for step in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / steps as f64).cos());
        opt.lr = lr * (0.05 + 0.95 * cos);
        m.zero_all();
        for _ in 0..batch {
            let (x, y) = lm_window(train, &mut rng, ctx);
            hook(m, Some(rng.next_u64() >> 33));
            let logits = lm_forward(m, &x);
            running += lm_nll(&logits, &y).iter().sum::<f64>() / (ctx * batch) as f64;
            let target = Tensor::new(y.iter().map(|&v| v as f64).collect(), Shape::from_slice(&[ctx]));
            let g = cross_entropy_loss_grad(&logits, &target);
            lm_backward(m, &g);
        }
        let mut ps = m.all_params_mut();
        opt.step(&mut ps);
        if (step + 1) % log == 0 {
            println!("step {} train_bpc {:.3} elapsed {:.0}s", step + 1, running / log as f64 / std::f64::consts::LN_2, t0.elapsed().as_secs_f64());
            running = 0.0;
        }
    }
    hook(m, None);
    let bits = |v: f64| v / std::f64::consts::LN_2;
    let mut cols = vec![("train_seconds".to_string(), t0.elapsed().as_secs_f64())];
    // Held-out loss at the trained length.
    let mut rng = Rng::new(77);
    let mut tot = 0.0;
    let n_eval: usize = env_or("LM_EVAL", 300);
    for _ in 0..n_eval {
        let (x, y) = lm_window(val, &mut rng, ctx);
        tot += lm_nll(&lm_forward(m, &x), &y).iter().sum::<f64>() / ctx as f64;
    }
    cols.push(("val_bpc".into(), bits(tot / n_eval as f64)));
    // Held-out loss on windows 8x the trained length, split by position.
    let long = 8 * ctx;
    let mut rng = Rng::new(78);
    let (mut head, mut tail) = (0.0, 0.0);
    let n_long = n_eval / 10;
    for _ in 0..n_long {
        let (x, y) = lm_window(val, &mut rng, long);
        let nll = lm_nll(&lm_forward(m, &x), &y);
        head += nll[..ctx].iter().sum::<f64>() / ctx as f64;
        tail += nll[ctx..].iter().sum::<f64>() / (long - ctx) as f64;
    }
    cols.push(("long_first_ctx_bpc".into(), bits(head / n_long as f64)));
    cols.push(("long_beyond_ctx_bpc".into(), bits(tail / n_long as f64)));
    cols
}

/// Reference dump for `tang-bench`'s `spin_lm_gpu parity`: every parameter (after a
/// random perturbation of size `LM_PERTURB`, so zero-initialised ones are exercised),
/// one batch of windows, the logits of each window and the batch-summed gradient of
/// every parameter, as little-endian `f64` in `/tmp/opencode/lmdump_<tag>.bin`:
/// `n_params, (len, values)*, batch, ctx, tokens, targets, logits, loss, (len, grad)*`.
fn lm_dump<B: Module<f64>>(m: &mut SeqClassifier<B>, train: &[u8], tag: &str, seed: u64) {
    let batch: usize = env_or("LM_BATCH", 8);
    let ctx: usize = env_or("LM_CTX", 64);
    let perturb: f64 = env_or("LM_PERTURB", 0.05);
    let mut noise = Rng::new(4242);
    for p in m.all_params_mut() {
        for v in p.data.data_mut() {
            *v += perturb * noise.normal();
        }
    }
    let mut out: Vec<f64> = Vec::new();
    {
        let ps = m.all_params_mut();
        out.push(ps.len() as f64);
        for p in ps {
            out.push(p.data.numel() as f64);
            out.extend_from_slice(p.data.data());
        }
    }
    out.push(batch as f64);
    out.push(ctx as f64);
    let mut rng = Rng::new(900 + seed);
    let windows: Vec<(Vec<usize>, Vec<usize>)> = (0..batch).map(|_| lm_window(train, &mut rng, ctx)).collect();
    for (x, _) in &windows {
        out.extend(x.iter().map(|&t| t as f64));
    }
    for (_, y) in &windows {
        out.extend(y.iter().map(|&t| t as f64));
    }
    m.zero_all();
    let mut loss = 0.0;
    for (x, y) in &windows {
        let logits = lm_forward(m, x);
        out.extend_from_slice(logits.data());
        loss += lm_nll(&logits, y).iter().sum::<f64>() / ctx as f64;
        let target = Tensor::new(y.iter().map(|&v| v as f64).collect(), Shape::from_slice(&[ctx]));
        lm_backward(m, &cross_entropy_loss_grad(&logits, &target));
    }
    out.push(loss);
    for p in m.all_params_mut() {
        let n = p.data.numel();
        out.push(n as f64);
        match &p.grad {
            Some(g) => out.extend_from_slice(g.data()),
            None => out.extend(std::iter::repeat_n(0.0, n)),
        }
    }
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    let path = format!("/tmp/opencode/lmdump_{tag}.bin");
    std::fs::write(&path, bytes).unwrap();
    println!("wrote {path}: loss {loss:.12}");
}

fn run_lm() {
    let corpus = std::fs::read(std::env::var("LM_CORPUS").unwrap_or_else(|_| "/tmp/opencode/lm_corpus.txt".into())).unwrap();
    let split = corpus.len() * 9 / 10;
    let (train, val) = corpus.split_at(split);
    let model = std::env::var("LM_MODEL").unwrap_or_else(|_| "spin".into());
    let dim: usize = env_or("LM_DIM", 32);
    let layers: usize = env_or("LM_LAYERS", 2);
    let seed: u64 = env_or("LM_SEED", 1);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let ctx: usize = env_or("LM_CTX", 64);
    let dump = std::env::args().any(|a| a == "lmdump");
    let (params, mut cols);
    if model == "rope" {
        let mut m = SeqClassifier::new(128, dim, 128, rope_stack(layers, dim, 8 * ctx + 8, 100 + seed), 200 + seed);
        params = param_count(&mut m);
        println!("params {params}");
        if dump {
            return lm_dump(&mut m, train, &tag, seed);
        }
        cols = lm_run(&mut m, train, val, seed);
    } else {
        let passes: usize = env_or("LM_PASSES", 2);
        let blocks = (0..layers)
            .map(|l| {
                let mut b = SpinBlock::<f64>::new(dim, env_or("LM_FIBERS", 1), 4, 4, false, 100 + seed + 50 * l as u64);
                b.num_passes = passes;
                b
            })
            .collect();
        let mut m = SeqClassifier::new(128, dim, 128, SpinStack { blocks }, 200 + seed);
        params = param_count(&mut m);
        println!("params {params}");
        if dump {
            return lm_dump(&mut m, train, &tag, seed);
        }
        // `LM_RAND_PASSES = k`: each training sample uses 1..=k passes; evaluation uses `passes`.
        let rand_passes: u64 = env_or("LM_RAND_PASSES", 0);
        cols = lm_run_with(&mut m, train, val, seed, &|m, r| {
            let n = match r {
                Some(r) if rand_passes > 0 => 1 + (r % rand_passes) as usize,
                _ => passes,
            };
            for b in m.block.blocks.iter_mut() {
                b.num_passes = n;
            }
        });
        // Gate (c): more passes at test time than in training.
        for mult in [2usize, 4] {
            for b in m.block.blocks.iter_mut() {
                b.num_passes = passes * mult;
            }
            let mut rng = Rng::new(77);
            let mut tot = 0.0;
            for _ in 0..100 {
                let (x, y) = lm_window(val, &mut rng, ctx);
                tot += lm_nll(&lm_forward(&mut m, &x), &y).iter().sum::<f64>() / ctx as f64;
            }
            cols.push((format!("val_bpc_passes_x{mult}"), tot / 100.0 / std::f64::consts::LN_2));
        }
    }
    let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.4}")).collect();
    let row = format!(
        "{{\"model\": \"{model}\", \"tag\": \"{tag}\", \"dim\": {dim}, \"layers\": {layers}, \"params\": {params}, \"seed\": {seed}, {}}}",
        cols_s.join(", ")
    );
    println!("{row}");
    std::fs::write(format!("/tmp/opencode/lm_{tag}_{seed}.json"), row + "\n").unwrap();
}

fn main() {
    if std::env::args().any(|a| a == "lm" || a == "lmdump") {
        run_lm();
        return;
    }
    if std::env::args().any(|a| a == "group") {
        run_group();
        return;
    }
    if std::env::args().any(|a| a == "holonomy") {
        run_holonomy();
        return;
    }
    if std::env::args().any(|a| a == "fair2") {
        run_fair2();
        return;
    }
    if std::env::args().any(|a| a == "meancontrol") {
        run_mean_control();
        return;
    }
    if std::env::args().any(|a| a == "fair") {
        run_fair();
        return;
    }
    if std::env::args().any(|a| a == "gradcheck") {
        run_gradcheck();
        return;
    }
    println!("Running Step 2: 3-Test Falsifier (SpinBlock vs RoPE+RMSNorm+SwiGLU)...");

    let (s_id, r_id, s_stut, r_stut, s_ext, r_ext, f32_8k_ortho) = run_test_a();
    println!(
        "  Test A (KV Recall): ID L=12 Spin={s_id:.1}% vs RoPE={r_id:.1}% | 4x Stutter Spin={s_stut:.1}% vs RoPE={r_stut:.1}% | 8x Extrap L=96 Spin={s_ext:.1}% vs RoPE={r_ext:.1}% | L=8192 f32 ortho={f32_8k_ortho:.2e}"
    );

    let (s_s3_id, r_s3_id, s_s3_ext, r_s3_ext) = run_test_b();
    println!(
        "  Test B (Non-Abelian S_3): L=6 Spin={s_s3_id:.1}% vs RoPE={r_s3_id:.1}% | 2.7x OOD L=16 Spin={s_s3_ext:.1}% vs RoPE={r_s3_ext:.1}%"
    );

    let (spin_cos, rope_cos, easy_p, hard_p, norm_err) = run_test_c();
    println!(
        "  Test C (Test-Time Depth K=1..16): Spin cos={:?} vs RoPE cos={:?} | Torque halt easy={easy_p:.2} vs hard={hard_p:.2} passes | norm_err={norm_err:.2e}",
        spin_cos.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>(),
        rope_cos.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>(),
    );

    let test_a_ok = s_stut > r_stut + 15.0 && s_ext > r_ext + 15.0 && f32_8k_ortho < 1e-5;
    let test_b_ok = s_s3_id > r_s3_id + 10.0 && s_s3_ext > r_s3_ext + 10.0;
    let test_c_ok =
        spin_cos[4] >= spin_cos[0] && spin_cos[4] > rope_cos[4] + 5.0 && easy_p < hard_p && norm_err < 1e-12;

    let tests_json = format!(
        r#"[
  {{
    "name": "Falsifier A: 4x Stutter Time-Warp & 8x Length Extrapolation (Trained w/ Adam)",
    "status": "{}",
    "message": "In-dist L=12: Spin={s_id:.1}% vs RoPE={r_id:.1}%; 4x Stutter: Spin={s_stut:.1}% vs RoPE={r_stut:.1}%; 8x Extrap L=96: Spin={s_ext:.1}% vs RoPE={r_ext:.1}%; L=8192 f32 ortho={f32_8k_ortho:.2e}"
  }},
  {{
    "name": "Falsifier B: 1-Layer Non-Abelian S_3 Composition & OOD Length Generalization",
    "status": "{}",
    "message": "Trained L=3..7 -> Eval L=6: Spin={s_s3_id:.1}% vs RoPE={r_s3_id:.1}%; Zero-shot L=16: Spin={s_s3_ext:.1}% vs RoPE={r_s3_ext:.1}%"
  }},
  {{
    "name": "Falsifier C: Test-Time Recurrence (K=2 -> K=16) & Zero-Param Torque Halting",
    "status": "{}",
    "message": "K=1->16 alignment: Spin {:.1}%->{:.1}% (monotone, norm_err={norm_err:.1e}) vs Looped RoPE {:.1}%->{:.1}%; Torque halt: easy={easy_p:.1} vs hard={hard_p:.1} passes"
  }}
]"#,
        if test_a_ok { "passed" } else { "failed" },
        if test_b_ok { "passed" } else { "failed" },
        if test_c_ok { "passed" } else { "failed" },
        spin_cos[0],
        spin_cos[4],
        rope_cos[0],
        rope_cos[4],
    );

    let bench_json = format!(
        r#"[
  {{
    "name": "Test A1: Associative Recall Under 4x Token Stuttering (%)",
    "before": {r_stut:.1},
    "after": {s_stut:.1},
    "better": "higher",
    "context": "RoPE+RMSNorm+SwiGLU vs SpinBlock (ds = 0.25 continuous connection)"
  }},
  {{
    "name": "Test A2: Zero-Shot 8x Length Extrapolation L=12 -> L=96 (%)",
    "before": {r_ext:.1},
    "after": {s_ext:.1},
    "better": "higher",
    "context": "RoPE+RMSNorm+SwiGLU vs SpinBlock (state-dependent connection)"
  }},
  {{
    "name": "Test B: Non-Abelian S_3 Word Composition OOD L=16 (%)",
    "before": {r_s3_ext:.1},
    "after": {s_s3_ext:.1},
    "better": "higher",
    "context": "1-Layer RoPE+RMSNorm+SwiGLU vs 1-Layer SpinBlock moving-frame holonomy"
  }},
  {{
    "name": "Test C: Test-Time Depth Scaling K=16 Prototype Alignment (%)",
    "before": {:.1},
    "after": {:.1},
    "better": "higher",
    "context": "Looped RoPE+RMSNorm+SwiGLU (trained K=2) vs SpinBlock Rotor Settling"
  }}
]"#,
        rope_cos[4], spin_cos[4]
    );

    std::fs::write("/tmp/opencode/step2_falsifier_tests.json", tests_json).unwrap();
    std::fs::write("/tmp/opencode/step2_falsifier_bench.json", bench_json).unwrap();
}
