//! Generated CUDA kernels run on the CPU: every kernel of a decode program
//! (`to_cuda_decode`) compiled as C++ by the host `g++` against a small
//! emulation of the CUDA builtins, each block's threads as OS threads
//! (`__syncthreads` a block barrier, warp shuffles through a per-warp
//! exchange with a warp barrier), blocks one after the other. A check of
//! the lowering itself (the very kernel sources a GPU would run, fused
//! ones included) against the interpreter without a GPU. Block-format
//! buffers (GGUF / DeepSeek weights, Q8x32 activations) hold their raw
//! words as on the device; `dp4a`, `__byte_perm` and the f16 conversion are
//! emulated, the int8 MMA by warp shuffles. One OS
//! thread per CUDA thread, blocks one after the other.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use tang_compile::tensor::cuda_gemv::DecodeProgram;
use tang_compile::tensor::TensorId;

const HEADER: &str = r#"
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <type_traits>
#include <vector>
using std::sqrt; using std::exp; using std::log; using std::round; using std::floor;
using std::ceil; using std::fabs; using std::exp2; using std::log2; using std::tanh;
struct tang_dim3 { unsigned x, y, z; };
inline thread_local tang_dim3 threadIdx;
inline tang_dim3 blockIdx, blockDim, gridDim;
struct float4 { float x, y, z, w; };
struct float2 { float x, y; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
struct uint4 { unsigned x, y, z, w; };
struct uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
static inline uint3 make_uint3(unsigned x, unsigned y, unsigned z) { return {x, y, z}; }
struct int4 { int x, y, z, w; };
#define __device__
#define __host__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __noinline__
template <class T> static inline T __ldg(const T* p) { return *p; }
static inline int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; i++) c += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
    return c;
}
static inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const uint64_t v = ((uint64_t)y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 4; i++) r |= (unsigned)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xFF) << (8 * i);
    return r;
}
static inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned sh) {
    sh &= 31; return sh ? (lo >> sh) | (hi << (32 - sh)) : lo;
}
static inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
static inline int __float_as_int(float f) { int u; std::memcpy(&u, &f, 4); return u; }
static inline float __int_as_float(int u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline int min(int a, int b) { return a < b ? a : b; }
static inline int max(int a, int b) { return a > b ? a : b; }
static inline unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
static inline unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
static inline float min(float a, float b) { return std::fmin(a, b); }
static inline float max(float a, float b) { return std::fmax(a, b); }
static inline float __fdividef(float a, float b) { return a / b; }
// glibc 2.40+ declares rsqrtf (extern): ours under another name
static inline float tang_rsqrtf(float x) { return 1.0f / std::sqrt(x); }
#define rsqrtf tang_rsqrtf
static inline float __frcp_rn(float x) { return 1.0f / x; }
static inline float tang_sw_h2f(unsigned short h) {
    unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float)(m | 1024), (int)e - 25);
    return s ? -v : v;
}
static inline unsigned short tang_sw_f2h(float f) {
    // round to nearest even through the hardware-free route: good enough
    // for the f32 checks here (no f16 buffers)
    unsigned u = __float_as_uint(f), s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 255) - 127 + 15;
    unsigned m = u & 0x7fffffu;
    if (e <= 0) return (unsigned short)s;
    if (e >= 31) return (unsigned short)(s | 0x7c00u);
    unsigned r = (unsigned)(e << 10) | (m >> 13);
    unsigned rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) r++;
    return (unsigned short)(s | r);
}
inline std::barrier<>* tang_block;
inline std::barrier<>* tang_warp[32];
inline uint64_t tang_xch[32][32];
static inline void __syncthreads() { tang_block->arrive_and_wait(); }
static inline int atomicAdd(int* p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline void __syncwarp(unsigned = 0xffffffffu) { tang_warp[threadIdx.x >> 5]->arrive_and_wait(); }
template <class T> static inline T tang_shfl(T v, int src_lane) {
    unsigned lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint64_t bits = 0; std::memcpy(&bits, &v, sizeof(T));
    tang_xch[w][lane] = bits;
    tang_warp[w]->arrive_and_wait();
    T r; uint64_t got = tang_xch[w][src_lane & 31]; std::memcpy(&r, &got, sizeof(T));
    tang_warp[w]->arrive_and_wait();
    return r;
}
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int off, int = 32) { return tang_shfl(v, (int)(threadIdx.x & 31) ^ off); }
template <class T> static inline T __shfl_down_sync(unsigned, T v, unsigned off, int = 32) {
    int l = (int)(threadIdx.x & 31) + (int)off; return tang_shfl(v, l < 32 ? l : (int)(threadIdx.x & 31));
}
template <class T> static inline T __shfl_up_sync(unsigned, T v, unsigned off, int = 32) {
    int l = (int)(threadIdx.x & 31) - (int)off; return tang_shfl(v, l >= 0 ? l : (int)(threadIdx.x & 31));
}
template <class T> static inline T __shfl_sync(unsigned, T v, int src, int width = 32) {
    int base = (int)(threadIdx.x & 31) & ~(width - 1); return tang_shfl(v, base + (src % width));
}
// wmma (16×16×8 tf32 / 16×16×16 f16, bf16): every lane holds the whole
// fragment and computes it, the warp kept in step around each call
namespace nvcuda { namespace wmma {
struct matrix_a {}; struct matrix_b {}; struct accumulator {};
struct row_major {}; struct col_major {};
namespace precision { struct tf32 {}; }
enum layout_t { mem_row_major, mem_col_major };
template <class U, int M, int N, int K, class T, class L = void> struct fragment {
    static constexpr int R = std::is_same<U, matrix_b>::value ? K : M;
    static constexpr int C = std::is_same<U, matrix_a>::value ? K : N;
    static constexpr int num_elements = R * C;
    float x[R * C];
};
template <class U, int M, int N, int K, class T, class L, class P>
static inline void load_matrix_sync(fragment<U, M, N, K, T, L>& f, const P* p, unsigned ldm) {
    __syncwarp();
    constexpr bool col = std::is_same<L, col_major>::value;
    for (int i = 0; i < f.R; i++) for (int j = 0; j < f.C; j++) f.x[i * f.C + j] = (float)(col ? p[j * ldm + i] : p[i * ldm + j]);
    __syncwarp();
}
template <class T, int M, int N, int K>
static inline void load_matrix_sync(fragment<accumulator, M, N, K, T>& f, const float* p, unsigned ldm, layout_t l) {
    __syncwarp();
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) f.x[i * N + j] = l == mem_col_major ? p[j * ldm + i] : p[i * ldm + j];
    __syncwarp();
}
template <class T, int M, int N, int K>
static inline void store_matrix_sync(float* p, const fragment<accumulator, M, N, K, T>& f, unsigned ldm, layout_t l) {
    __syncwarp();
    if ((threadIdx.x & 31) == 0)
        for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) (l == mem_col_major ? p[j * ldm + i] : p[i * ldm + j]) = f.x[i * N + j];
    __syncwarp();
}
template <class U, int M, int N, int K, class T, class L>
static inline void fill_fragment(fragment<U, M, N, K, T, L>& f, float v) { for (int i = 0; i < f.num_elements; i++) f.x[i] = v; }
template <class A, class B, class Cf, class Df>
static inline void mma_sync(Df& d, const A& a, const B& b, const Cf& c) {
    constexpr int M = A::R, K = A::C, N = B::C;
    float t[M * N];
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
        float s = c.x[i * N + j];
        for (int k = 0; k < K; k++) s += a.x[i * K + k] * b.x[k * N + j];
        t[i * N + j] = s;
    }
    for (int i = 0; i < M * N; i++) d.x[i] = t[i];
}
}}
template <class F> static void tang_launch(unsigned blocks, unsigned threads, F f) {
    gridDim = {blocks, 1, 1};
    blockDim = {threads, 1, 1};
    for (unsigned b = 0; b < blocks; b++) {
        blockIdx = {b, 0, 0};
        std::barrier<> block((std::ptrdiff_t)threads);
        tang_block = &block;
        std::vector<std::barrier<>*> ws;
        for (unsigned w = 0; w * 32 < threads; w++) {
            unsigned n = threads - w * 32 < 32 ? threads - w * 32 : 32;
            ws.push_back(new std::barrier<>((std::ptrdiff_t)n));
            tang_warp[w] = ws.back();
        }
        std::vector<std::thread> ts;
        for (unsigned t = 0; t < threads; t++) {
            ts.emplace_back([t, &f] {
                threadIdx = {t, 0, 0};
                f();
                tang_warp[t >> 5]->arrive_and_drop();
                tang_block->arrive_and_drop();
            });
        }
        for (auto& t : ts) t.join();
        for (auto* w : ws) delete w;
    }
}
"#;

/// [`host_source`]'s stand-in for the `mma.sync` m16n8k32 s8 asm in
/// `tang_mma_s8(d, a, b0, b1)` (fragment layout as the PTX ISA's).
const MMA_S8_EMU: &str = r#"{
        const int tang_l = (int)(threadIdx.x & 31), tang_gq = tang_l >> 2, tang_tg = tang_l & 3;
        int tang_acc[4] = {0, 0, 0, 0};
        for (int t = 0; t < 4; t++)
            for (int h = 0; h < 2; h++) {
                const unsigned r0 = __shfl_sync(0xffffffffu, a[2 * h], tang_gq * 4 + t);
                const unsigned r1 = __shfl_sync(0xffffffffu, a[2 * h + 1], tang_gq * 4 + t);
                const unsigned bv = h ? b1 : b0;
                const unsigned c0 = __shfl_sync(0xffffffffu, bv, (2 * tang_tg) * 4 + t);
                const unsigned c1 = __shfl_sync(0xffffffffu, bv, (2 * tang_tg + 1) * 4 + t);
                tang_acc[0] = __dp4a((int)r0, (int)c0, tang_acc[0]);
                tang_acc[1] = __dp4a((int)r0, (int)c1, tang_acc[1]);
                tang_acc[2] = __dp4a((int)r1, (int)c0, tang_acc[2]);
                tang_acc[3] = __dp4a((int)r1, (int)c1, tang_acc[3]);
            }
        d[0] = tang_acc[0]; d[1] = tang_acc[1]; d[2] = tang_acc[2]; d[3] = tang_acc[3];
    }
"#;

/// A kernel source made host C++: the PTX `asm` conversions replaced,
/// `extern "C"` dropped (each kernel lives in its own namespace), dynamic
/// shared memory as a static array of `TANG_SMEM` bytes.
fn host_source(src: &str) -> String {
    let src = &format!("#define TANG_HOST_EMU 1\n{src}");
    let mut s = src
        .replace(
            r#"asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(s));"#,
            "f = tang_sw_h2f(s);",
        )
        .replace(
            r#"asm("cvt.rn.f16.f32 %0, %1;" : "=h"(s) : "f"(f));"#,
            "s = tang_sw_f2h(f);",
        )
        .replace(
            r#"asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));"#,
            "f = tang_sw_h2f(h);",
        )
        .replace("extern \"C\" ", "")
        .replace("#include <mma.h>", "");
    // the int8 MMA (m16n8k32 s8): each lane gathers its A rows (gq, gq + 8)
    // and B columns (2 tig, + 1) from the lanes holding them, by shuffles
    if let Some(i) = s.find("asm volatile(\"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32") {
        let end = i + s[i..].find(");\n").unwrap() + 2;
        s.replace_range(i..end, MMA_S8_EMU);
    }
    let smem = src
        .lines()
        .find_map(|l| l.strip_prefix("#define TANG_SMEM "))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if let Some(i) = s.find("extern __shared__") {
        // `extern __shared__ T name[];` → a static array as wide
        let end = i + s[i..].find(';').unwrap();
        let decl = s[i..end].replace("extern __shared__", "static");
        let decl = decl.replace("[]", &format!("[{}]", smem.max(16) / 4 + 4));
        s.replace_range(i..end, &decl);
    }
    s
}

/// Runs `dp` on the CPU with graph input `k` holding `inputs[k]` (every
/// other buffer zero; a block-format input as its raw words, f32 bits) and
/// returns the values of `outs` (f32 outputs).
pub fn run(dp: &DecodeProgram, inputs: &[Vec<f32>], outs: &[TensorId]) -> Vec<Vec<f32>> {
    let p = &dp.program;
    let bi = |t: TensorId| {
        let t = p.storage(t);
        p.buffers
            .iter()
            .position(|b| b.node == t)
            .expect("tensor has no buffer")
    };
    // kernels in translation units of `PER_TU`, compiled in parallel (one
    // file of a few hundred kernels takes g++ more memory than a step's
    // weights)
    const PER_TU: usize = 8;
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "tang-cuda-cpu-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tang_cpu.h"), HEADER).unwrap();
    let launch = |j: usize| -> String {
        let k = &p.kernels[j];
        let mut args: Vec<String> = k
            .reads
            .iter()
            .map(|&t| format!("B[{}].data()", bi(t)))
            .collect();
        for t in k.outputs() {
            args.push(format!("B[{}].data()", bi(t)));
        }
        args.push(format!("{}u", k.points));
        let blocks = k.count.div_ceil(k.workgroup_size);
        format!(
            "void run_k{j}(std::vector<std::vector<float>>& B) {{ tang_launch({blocks}u, {}u, [&] {{ k{j}::main0({}); }}); }}\n",
            k.workgroup_size,
            args.join(", ")
        )
    };
    let nk = p.kernels.len();
    let mut units = Vec::new();
    for (u, j0) in (0..nk).step_by(PER_TU).enumerate() {
        let mut cpp = String::from("#include \"tang_cpu.h\"\n");
        for j in j0..(j0 + PER_TU).min(nk) {
            writeln!(
                cpp,
                "namespace k{j} {{\n{}\n}}",
                host_source(&p.kernels[j].source)
            )
            .unwrap();
            cpp.push_str(&launch(j));
        }
        let f = dir.join(format!("k{u}.cpp"));
        std::fs::write(&f, cpp).unwrap();
        units.push(f);
    }
    let mut cpp = String::from("#include \"tang_cpu.h\"\n");
    for j in 0..nk {
        writeln!(cpp, "void run_k{j}(std::vector<std::vector<float>>& B);").unwrap();
    }
    cpp.push_str("int main(int argc, char** argv) {\n");
    writeln!(
        cpp,
        "    std::vector<std::vector<float>> B({});",
        p.buffers.len()
    )
    .unwrap();
    for (j, b) in p.buffers.iter().enumerate() {
        let words = b.format.words(b.len).max(1);
        writeln!(cpp, "    B[{j}].assign({words} + 4, 0.0f);").unwrap();
    }
    cpp.push_str("    FILE* in = std::fopen(argv[1], \"rb\");\n");
    for (j, b) in p.buffers.iter().enumerate() {
        if let Some(k) = b.input {
            let n = inputs[k].len();
            let words = b.format.words(b.len).max(1);
            assert!(n <= words, "input {k}: {n} words, buffer {words}");
            writeln!(
                cpp,
                "    if (std::fread(B[{j}].data(), 4, {n}, in) != {n}) return 2;"
            )
            .unwrap();
        }
    }
    cpp.push_str("    std::fclose(in);\n");
    for j in 0..nk {
        writeln!(cpp, "    run_k{j}(B);").unwrap();
    }
    cpp.push_str("    FILE* o = std::fopen(argv[2], \"wb\");\n");
    for &t in outs {
        let j = bi(t);
        writeln!(
            cpp,
            "    std::fwrite(B[{j}].data(), 4, {}, o);",
            p.buffers[j].format.words(p.buffers[j].len).max(1)
        )
        .unwrap();
    }
    cpp.push_str("    std::fclose(o);\n    return 0;\n}\n");
    let main = dir.join("main.cpp");
    std::fs::write(&main, &cpp).unwrap();
    units.push(main);
    let (exe, fin, fout) = (dir.join("prog"), dir.join("in.bin"), dir.join("out.bin"));
    let jobs = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(8);
    let objs: Vec<PathBuf> = units.iter().map(|u| u.with_extension("o")).collect();
    for chunk in units.iter().zip(&objs).collect::<Vec<_>>().chunks(jobs) {
        let kids: Vec<_> = chunk
            .iter()
            .map(|(u, o)| {
                Command::new("g++")
                    .args(["-std=c++20", "-O1", "-w", "-pthread", "-c", "-o"])
                    .arg(o)
                    .arg(u)
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("g++")
            })
            .collect();
        for ((u, _), kid) in chunk.iter().zip(kids) {
            let out = kid.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "g++ failed on {}:\n{}",
                u.display(),
                String::from_utf8_lossy(&out.stderr)
                    .lines()
                    .take(40)
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
    }
    let ld = Command::new("g++")
        .args(["-pthread", "-o"])
        .arg(&exe)
        .args(&objs)
        .output()
        .expect("g++");
    assert!(
        ld.status.success(),
        "link failed: {}",
        String::from_utf8_lossy(&ld.stderr)
    );
    let mut bytes = Vec::new();
    for b in &p.buffers {
        if let Some(k) = b.input {
            bytes.extend(inputs[k].iter().flat_map(|x| x.to_le_bytes()));
        }
    }
    std::fs::write(&fin, bytes).unwrap();
    let st = Command::new(&exe).arg(&fin).arg(&fout).status().unwrap();
    assert!(st.success(), "{} exited {st}", exe.display());
    let raw = std::fs::read(&fout).unwrap();
    let mut words = raw
        .chunks(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let got = outs
        .iter()
        .map(|&t| {
            let b = &p.buffers[bi(t)];
            // a block-format output comes back as its raw words
            let n = b.format.words(b.len).max(1);
            (&mut words).take(n).collect()
        })
        .collect();
    let _ = std::fs::remove_dir_all(&dir);
    got
}

#[cfg(test)]
mod tests {
    use crate::derive_all::*;
    use tang_compile::tensor::cuda_gemv::DecodeOpts;
    use tang_compile::tensor::step::{Rows, StepInput};
    use tang_compile::tensor::TensorId;

    /// The tiny coder-next step (prefill 5 tokens on the interpreter, one
    /// derived step) as its CUDA decode program run on the CPU, against
    /// the interpreter's step: `(worst rel err, kernels)`.
    pub(crate) fn coder_step_on_cpu(
        opts: &DecodeOpts,
        keep_residual: bool,
        staged: bool,
        cokernels: bool,
    ) -> (f64, usize) {
        let m = coder();
        let w = weights(&m);
        let p0 = 5;
        let k = 1;
        let toks: Vec<f64> = (0..p0 + k)
            .map(|i| ((37 * i + 5) % vocab(&m)) as f64)
            .collect();
        let ins = |t: &[f64]| -> Vec<Vec<f64>> {
            m.inputs
                .iter()
                .map(|(n, _)| {
                    if n == "tokens" {
                        t.to_vec()
                    } else {
                        w[n].clone()
                    }
                })
                .collect()
        };
        let st = derive(&m, k, Rows::All).unwrap();
        let nodes: Vec<TensorId> = st.caches.iter().map(|c| c.node).collect();
        let pre =
            m.g.bind(&[("T", p0)])
                .unwrap()
                .eval(&ins(&toks[..p0]), &nodes);
        let caches: Vec<Vec<f64>> = st
            .caches
            .iter()
            .zip(pre)
            .map(|(c, v)| seed(&m, c, v, p0))
            .collect();
        let step_ins: Vec<Vec<f64>> = st
            .inputs
            .iter()
            .map(|&x| match x {
                StepInput::Pos => vec![p0 as f64],
                StepInput::New(_) => toks[p0..p0 + k].to_vec(),
                StepInput::Same(i) => w[&m.inputs[i].0].clone(),
                StepInput::Cache(c) => caches[c].clone(),
            })
            .collect();
        let mut ids = st.outputs.clone();
        ids.extend(st.caches.iter().map(|c| c.updated));
        let want = st.graph.eval(&step_ins, &ids);
        let n = ids.len();
        let mut keep = ids.clone();
        if keep_residual {
            let pg =
                crate::ir_coder_prefill::prefill_graph(&crate::ir_coder_prefill::CoderDims::tiny());
            keep.extend(crate::ir_coder_real::residual_stream(&st.graph, &pg));
        }
        let (g, keep) = st.graph.substitute_maps(&keep);
        let (mut g, keep) = g.eliminate_common(&keep);
        let outs = keep[..n].to_vec();
        if staged {
            let k = g.schedule_staged_stats(&outs, &[]);
            assert!(k > 0, "no statistic staged");
            let m = g.schedule_small_maps(&outs, &[]);
            assert!(m > 0, "no small map inlined");
        }
        if cokernels {
            let (a, b) = g.schedule_cokernels(&outs, opts);
            eprintln!("cokernels: {a} inlined and stored, {b} side jobs");
            assert!(a + b > 0, "no multi-output kernel");
            if std::env::var("LIST").is_ok() {
                for (i, nd) in g.nodes().iter().enumerate() {
                    if let Some(h) = nd.host {
                        eprintln!("host n{i} {:?} -> n{}", nd.shape, h.index());
                    }
                }
            }
        }
        let dp = g.to_cuda_decode(&outs, opts);
        let nk = dp.program.kernels.len();
        if std::env::var("LIST").is_ok() {
            for k in &dp.program.kernels {
                eprintln!(
                    "K n{} writes {:?} | {}",
                    k.node.index(),
                    k.writes.iter().map(|t| t.index()).collect::<Vec<_>>(),
                    k.source.lines().next().unwrap_or("")
                );
            }
        }
        // NaN in unwritten cache rows: zero for the run (masked anyway),
        // skipped in the comparison
        let words: Vec<Vec<f32>> = step_ins
            .iter()
            .map(|v| {
                v.iter()
                    .map(|&x| if x.is_nan() { 0.0 } else { x as f32 })
                    .collect()
            })
            .collect();
        // the router's top-k is the warp select (not the generic combine)
        assert!(
            dp.program
                .kernels
                .iter()
                .any(|k| k.source.contains("warp select"))
                || std::env::var("TANG_TOPK_SELECT").is_ok_and(|v| v == "0"),
            "no top-k warp select"
        );
        let got = super::run(&dp, &words, &outs);
        let mut worst = 0.0f64;
        for (oi, (gv, wv)) in got.iter().zip(&want).enumerate() {
            let (gk, wk): (Vec<f64>, Vec<f64>) = gv
                .iter()
                .zip(wv)
                .filter(|(_, w)| !w.is_nan())
                .map(|(a, b)| (*a as f64, *b))
                .unzip();
            let e = rel(&gk, &wk);
            if e > 1e-4 {
                eprintln!("output {oi} (node {}): rel err {e:.2e}", outs[oi].index());
            }
            worst = worst.max(e);
        }
        (worst, nk)
    }

    /// The tiny coder step with multi-output kernels
    /// (`schedule_cokernels`: residual adds folded into their norms, the
    /// conv window into the conv, ring and state updates as side jobs)
    /// against the interpreter, and the kernel counts with and without.
    #[test]
    fn coder_step_cokernels_run_on_the_cpu() {
        let (e0, n0) = coder_step_on_cpu(&DecodeOpts::default(), true, true, false);
        let (e1, n1) = coder_step_on_cpu(&DecodeOpts::default(), true, true, true);
        eprintln!(
            "tiny coder step: {n0} kernels (rel err {e0:.2e}) -> {n1} with multi-output \
             kernels (rel err {e1:.2e} vs interpreter)"
        );
        assert!(e1 < 1e-4, "{e1}");
        assert!(n1 < n0, "{n1} >= {n0}");
    }

    #[test]
    fn coder_step_kernels_run_on_the_cpu() {
        for staged in [false, true] {
            let (e, nk) = coder_step_on_cpu(&DecodeOpts::default(), true, staged, false);
            eprintln!(
                "tiny coder step (staged stats {staged}): {nk} CUDA kernels on the CPU vs \
                 interpreter: rel err {e:.2e}"
            );
            assert!(e < 1e-4, "{e}");
        }
    }

    /// The shapes `schedule_cokernels` fuses at real size, on a small
    /// graph: a residual add read by its RMSNorm (whose sum of squares
    /// is staged) and by a later map, the norm read by its Q8x32 copy
    /// and the later map; a zero-padded conv window (old ring rows, then
    /// the new row) read by a depthwise conv and by the shifted ring;
    /// an independent state update. Multi-output kernels against the
    /// one-output kernels, on the CPU: the same bytes, fewer launches.
    #[test]
    fn cokernel_patterns_match_unfused() {
        use tang::Scalar;
        use tang_compile::tensor::{Arg, Dim, Form, Format, Monoid, Precision, TensorGraph, View};
        let (d, c) = (256usize, 64usize);
        let mut g = TensorGraph::new();
        let x = g.input(&[1, d]);
        let r = g.input(&[1, d]);
        let w = g.input(&[1, d]);
        let ring = g.input(&[3, c]);
        let new = g.input(&[1, c]);
        let kw = g.input(&[c, 4]);
        let st = g.input(&[c, 8]);
        let a = g.map(&[x, r], |v| v[0] + v[1]).unwrap();
        let sq = g.map(&[a], |v| v[0] * v[0]).unwrap();
        let ss = g.reduce(sq, 1, Monoid::sum()).unwrap();
        let ssb = g.broadcast(ss, &[Dim::Fixed(1), Dim::Fixed(d)]).unwrap();
        let nrm = g
            .map(&[a, ssb, w], |v| {
                let one = tang_expr::ExprId::ONE;
                let k = tang_expr::ExprId::from_f64(1.0 / d as f64);
                let eps = tang_expr::ExprId::from_f64(1e-6);
                v[0] * (one / (v[1] * k + eps).sqrt()) * v[2]
            })
            .unwrap();
        let q = g.map(&[nrm], |v| v[0]).unwrap();
        g.set_precision(q, Precision::storage(Format::Q8x32));
        let m = g.map(&[nrm, a], |v| v[0] * v[1]).unwrap();
        // win[t, ch] = ring[t, ch] (t < 3), new[t - 3, ch] (t = 3)
        let f = |coefs: &[i64], offset: i64| Form {
            coefs: coefs.to_vec(),
            offset,
        };
        let pad = |forms: Vec<Form>| {
            View {
                forms,
                guard: false,
                gather: None,
            }
            .guarded()
        };
        let win = g
            .comp(
                &[4, c],
                &[] as &[usize],
                vec![
                    Arg {
                        src: ring,
                        view: pad(vec![f(&[1, 0], 0), f(&[0, 1], 0)]),
                    },
                    Arg {
                        src: new,
                        view: pad(vec![f(&[1, 0], -3), f(&[0, 1], 0)]),
                    },
                ],
                None,
                |v| vec![v[0] + v[1]],
            )
            .unwrap();
        let conv = g
            .comp(
                &[c],
                &[4],
                vec![
                    Arg {
                        src: win,
                        view: View::pick(2, &[Some(1), Some(0)]),
                    },
                    Arg {
                        src: kw,
                        view: View::pick(2, &[Some(0), Some(1)]),
                    },
                ],
                Some(Monoid::sum()),
                |v| vec![v[0] * v[1]],
            )
            .unwrap();
        let shifted = g
            .comp(
                &[3, c],
                &[] as &[usize],
                vec![Arg {
                    src: win,
                    view: View {
                        forms: vec![f(&[1, 0], 1), f(&[0, 1], 0)],
                        guard: false,
                        gather: None,
                    },
                }],
                None,
                |v| vec![v[0]],
            )
            .unwrap();
        let upd = g
            .comp(
                &[c, 8],
                &[] as &[usize],
                vec![
                    Arg {
                        src: st,
                        view: View::identity(2, 2),
                    },
                    Arg {
                        src: new,
                        view: View::pick(2, &[None, Some(0)]),
                    },
                ],
                None,
                |v| vec![v[0] * tang_expr::ExprId::from_f64(0.5) + v[1]],
            )
            .unwrap();
        let outs0 = [a, m, q, conv, shifted, upd];
        let mut keep = outs0.to_vec();
        keep.extend([nrm, win]);
        let (mut g, keep) = g.substitute_maps(&keep);
        let outs = keep[..outs0.len()].to_vec();
        assert!(g.schedule_staged_stats(&outs, &[]) > 0);
        let ins: Vec<Vec<f32>> = [d, d, d, 3 * c, c, 4 * c, 8 * c]
            .iter()
            .enumerate()
            .map(|(k, &n)| {
                (0..n)
                    .map(|i| (((i * 37 + k * 11) % 101) as f32 - 50.0) / 23.0)
                    .collect()
            })
            .collect();
        let run = |g: &TensorGraph| {
            let dp = g.to_cuda_decode(&outs, &DecodeOpts::default());
            (super::run(&dp, &ins, &outs), dp.program.kernels.len())
        };
        let (one, n1) = run(&g);
        let mut fg = g.clone();
        let (ai, bj) = fg.schedule_cokernels(&outs, &DecodeOpts::default());
        let (multi, nm) = run(&fg);
        let bits = |v: &[Vec<f32>]| {
            v.iter()
                .map(|o| o.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        eprintln!(
            "cokernel patterns: {n1} one-output kernels -> {nm} ({ai} inlined and stored, \
             {bj} side jobs); bytes identical: {}",
            bits(&one) == bits(&multi)
        );
        assert!(one.iter().all(|o| o.iter().any(|&x| x != 0.0)));
        assert!(nm < n1);
        assert_eq!(bits(&one), bits(&multi));
    }

    /// An RMSNorm stored as Q8x32 (what an int8 GEMV reads): the sum of
    /// squares staged into the norm's kernel (`schedule_staged_stats`,
    /// one launch) against its own warp kernel plus the transpiled Q8x32
    /// writer (two launches), on the CPU: the same bytes, codes and
    /// scales.
    #[test]
    fn staged_q8_norm_matches_two_kernels() {
        use tang::Scalar;
        use tang_compile::tensor::{Dim, Format, Monoid, Precision, TensorGraph};
        for f in [Format::Q8x32, Format::Q8x32F] {
            let d = 256;
            let mut g = TensorGraph::new();
            let x = g.input(&[Dim::Fixed(2), Dim::Fixed(d)]);
            let w = g.input(&[Dim::Fixed(1), Dim::Fixed(d)]);
            let sq = g.map(&[x], |v| v[0] * v[0]).unwrap();
            let ss = g.reduce(sq, 1, Monoid::sum()).unwrap();
            let ssb = g.broadcast(ss, &[Dim::Fixed(2), Dim::Fixed(d)]).unwrap();
            let wb = g.broadcast(w, &[Dim::Fixed(2), Dim::Fixed(d)]).unwrap();
            let y = g
                .map(&[x, ssb, wb], |v| {
                    let one = tang_expr::ExprId::ONE;
                    let k = <tang_expr::ExprId as tang::Scalar>::from_f64(1.0 / d as f64);
                    let eps = <tang_expr::ExprId as tang::Scalar>::from_f64(1e-6);
                    v[0] * (one / (v[1] * k + eps).sqrt()) * v[2]
                })
                .unwrap();
            g.set_precision(y, Precision::storage(f));
            let (g, outs) = g.substitute_maps(&[y]);
            let xs: Vec<f32> = (0..2 * d)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
                .collect();
            let ws: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 / 9.0).collect();
            let run = |g: &TensorGraph| {
                let dp = g.to_cuda_decode(&outs, &DecodeOpts::default());
                let nk = dp.program.kernels.len();
                (
                    super::run(&dp, &[xs.clone(), ws.clone()], &outs).remove(0),
                    nk,
                )
            };
            let (two, n2) = run(&g);
            let mut sg = g.clone();
            assert_eq!(sg.schedule_staged_stats(&outs, &[]), 1);
            let (one, n1) = run(&sg);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            eprintln!(
                "{f:?} norm: {n2} kernels unfused, {n1} staged; bytes identical: {}",
                bits(&two) == bits(&one)
            );
            assert_eq!((n2, n1), (2, 1));
            assert!(two.iter().any(|&x| x != 0.0));
            assert_eq!(bits(&two), bits(&one), "{f:?}");
        }
    }

    /// The prefill GEMM tile ([`Stage::Tile`]) on Q4_K / Q5_K / Q8_0
    /// weights, 80 positions × 144 rows (both tile edges partial), against
    /// the decode GEMV and the 8-position MMA tile: same products and
    /// scales, only the summation order differs.
    #[test]
    fn int8_tile_matches_gemv_and_mma() {
        use tang_compile::tensor::{
            Arg, Dim, Format, IntMma, Monoid, Precision, Stage, TensorGraph, View,
        };
        let (p, r, k) = (80usize, 144usize, 512usize);
        // a 2 × 2 grid: below the GPU's small-grid cutoff
        std::env::set_var("TANG_INT8_TILE_MIN", "0");
        for f in [Format::Q4K, Format::Q5K, Format::Q8_0] {
            let (per, bytes) = match f {
                Format::Q4K => (256, 144),
                Format::Q5K => (256, 176),
                _ => (32, 34),
            };
            // raw weight bytes: pseudo-random codes, small f16 scales
            let row_bytes = k / per * bytes;
            let mut wb = vec![0u8; r * row_bytes];
            let mut st = 0x9e3779b9u32;
            for v in wb.iter_mut() {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                *v = st as u8;
            }
            for blk in 0..r * k / per {
                let o = blk * bytes;
                // d ≈ 0.004–0.008 (f16 0x1C00 + low bits), dmin likewise
                wb[o] &= 0x3F;
                wb[o + 1] = 0x1C;
                if per == 256 {
                    wb[o + 2] &= 0x3F;
                    wb[o + 3] = 0x1C;
                }
            }
            let words: Vec<f32> = wb
                .chunks(4)
                .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect();
            let xs: Vec<f32> = (0..p * k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
                .collect();
            let mut g = TensorGraph::new();
            let x = g.input(&[Dim::Fixed(p), Dim::Fixed(k)]);
            let w = g.input(&[Dim::Fixed(r), Dim::Fixed(k)]);
            g.set_precision(w, Precision::storage(f));
            let c = g
                .comp(
                    &[Dim::Fixed(p), Dim::Fixed(r)],
                    &[Dim::Fixed(k)],
                    vec![
                        Arg {
                            src: w,
                            view: View::pick(3, &[Some(1), Some(2)]),
                        },
                        Arg {
                            src: x,
                            view: View::pick(3, &[Some(0), Some(2)]),
                        },
                    ],
                    Some(Monoid::sum()),
                    |v| vec![v[0] * v[1]],
                )
                .unwrap();
            let (g, outs, sched) = g.schedule_block_weights(&[c]);
            let mut keep = outs.clone();
            keep.extend(&sched.copies);
            let ci = (0..g.nodes().len())
                .find(|&i| g.nodes()[i].int_mma.is_some())
                .expect("an int8 contraction");
            let run = |stage: Stage| {
                let mut g = g.clone();
                g.set_int_mma(
                    tang_compile::tensor::TensorId::from_index(ci),
                    Some(IntMma {
                        stage,
                        ksplit: 1,
                        pos_tile: 1,
                    }),
                );
                let dp = g.to_cuda_decode(&outs, &DecodeOpts::default());
                let src = dp
                    .program
                    .kernels
                    .iter()
                    .any(|k| k.source.contains("float2* XSs = Ss + 128"));
                assert_eq!(src, stage == Stage::Tile, "{f:?} {stage:?}: tile kernel");
                super::run(&dp, &[xs.clone(), words.clone()], &outs).remove(0)
            };
            let gemv = run(Stage::Gemv);
            let mma = run(Stage::Mma);
            let tile = run(Stage::Tile);
            let scale = gemv.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = |a: &[f32], b: &[f32]| {
                a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
            };
            let (dm, dt) = (diff(&gemv, &mma), diff(&gemv, &tile));
            eprintln!("{f:?}: max |out| {scale:.3}, mma vs gemv {dm:.2e}, tile vs gemv {dt:.2e}");
            assert!(scale > 0.0 && gemv.iter().all(|v| v.is_finite()));
            assert!(dt < 1e-5 && dm < 1e-5, "{f:?}: mma {dm:.2e} tile {dt:.2e}");
            let _ = keep;
        }
    }

    /// Top-k reductions (k = 512 over rows longer than a chunk, with
    /// ties; argmax over a vocab-sized row) lower to the block-select
    /// kernel, and it agrees with the interpreter.
    #[test]
    fn topk_select_kernel_runs_on_the_cpu() {
        use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, View};
        let arg = |src, forms: Vec<Form>| Arg {
            src,
            view: View {
                gather: None,
                guard: false,
                forms,
            },
        };
        for (rows, n, k, argmax) in [
            (2usize, 1500usize, 512usize, false),
            (3, 5000, 32, false),
            (1, 300, 64, false),
            (2, 3000, 1, true),
        ] {
            let mut g = TensorGraph::new();
            let x = g.input(&[rows, n]);
            let j = g.iota(&[rows, n], 1);
            let m = if argmax {
                Monoid::argmax()
            } else {
                Monoid::topk(k)
            };
            let top = g
                .comp_tuple(
                    &[rows, 2 * k],
                    &[n],
                    vec![
                        arg(x, vec![Form::unit(2, 0), Form::unit(2, 1)]),
                        arg(j, vec![Form::unit(2, 0), Form::unit(2, 1)]),
                    ],
                    Some(m),
                    |v| {
                        let mut o = vec![v[1], v[0]];
                        for _ in 1..k {
                            o.push(<tang_expr::ExprId as tang::Scalar>::from_f64(0.0));
                            o.push(<tang_expr::ExprId as tang::Scalar>::from_f64(
                                -(f32::MAX as f64),
                            ));
                        }
                        o
                    },
                )
                .unwrap();
            // values on a coarse grid: many ties
            let vals: Vec<f64> = (0..rows * n)
                .map(|i| ((i * 7919 + 13) % 97) as f64 * 0.25 - 9.0)
                .collect();
            let want = g.eval(std::slice::from_ref(&vals), &[top]).remove(0);
            let dp = g.to_cuda_decode(&[top], &DecodeOpts::default());
            let src = &dp
                .program
                .kernels
                .iter()
                .map(|k| k.source.clone())
                .collect::<Vec<_>>()
                .join("\n");
            // argmax (k < 32) stays on the generic warp combine
            assert_eq!(
                src.contains("block select"),
                k >= 32,
                "block select lowering"
            );
            let vf: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            let got = super::run(&dp, &[vf], &[top]).remove(0);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(&want) {
                assert_eq!(*a as f64, *b, "rows {rows} n {n} k {k}");
            }
            eprintln!("top-{k} over {n} x {rows} rows: kernel = interpreter");
        }
    }

    /// The derived DS step (tiny_full: Engram, ratio-1 KV, candidate
    /// blocks) as its CUDA decode program on the CPU, against the
    /// interpreter.
    #[test]
    fn ds_step_kernels_run_on_the_cpu() {
        use crate::ir_ds_prefill::tests::{rel, step_case};
        let (st, ins, ids, want, engram) =
            step_case(&crate::ir_ds_prefill::DsDims::tiny_full(), 5, 1);
        assert!(!engram.is_empty());
        let dp = st.graph.to_cuda_decode(&ids, &DecodeOpts::default());
        let words: Vec<Vec<f32>> = ins
            .iter()
            .map(|v| {
                v.iter()
                    .map(|&x| if x.is_nan() { 0.0 } else { x as f32 })
                    .collect()
            })
            .collect();
        let got = super::run(&dp, &words, &ids);
        let mut worst = 0.0f64;
        for (g, w) in got.iter().zip(&want) {
            let (a, b): (Vec<f64>, Vec<f64>) = g
                .iter()
                .zip(w)
                .filter(|(_, w)| !w.is_nan())
                .map(|(a, b)| (*a as f64, *b))
                .unzip();
            worst = worst.max(rel(&a, &b));
        }
        eprintln!(
            "ds tiny_full step: {} CUDA kernels on the CPU vs interpreter: rel err {worst:.2e}",
            dp.program.kernels.len()
        );
        assert!(worst < 1e-4, "{worst}");
    }

    /// Chunked prefill from an empty cache, then decode, with every step
    /// run as its CUDA program on the CPU: each chunk is the derived step
    /// with `k = chunk` (it writes the caches), each decode step `k = 1`
    /// reads them. The logits of every step against the full prefill on
    /// the interpreter: `(worst rel err, kernels per step)`.
    pub(crate) fn chunked_then_decode(m: &Model, ks: &[usize]) -> (f64, Vec<usize>) {
        let (e, nk, _) = chunked_then_decode_grouped(m, ks, 0);
        (e, nk)
    }

    /// [`chunked_then_decode`] with routed experts sorted by expert
    /// (`schedule_expert_groups`) in steps of at least `group` (token,
    /// slot) positions (0: never); also returns the caches after the last
    /// step.
    pub(crate) fn chunked_then_decode_grouped(
        m: &Model,
        ks: &[usize],
        group: usize,
    ) -> (f64, Vec<usize>, Vec<Vec<f32>>) {
        let w = weights(m);
        let total: usize = ks.iter().sum();
        assert!(total <= m.cap);
        let toks: Vec<f64> = (0..total)
            .map(|i| ((37 * i + 5) % vocab(m)) as f64)
            .collect();
        let ins = |t: &[f64]| -> Vec<Vec<f64>> {
            m.inputs
                .iter()
                .map(|(n, _)| {
                    if n == "tokens" {
                        t.to_vec()
                    } else {
                        w[n].clone()
                    }
                })
                .collect()
        };
        let mut caches: Option<Vec<Vec<f32>>> = None;
        let (mut pos, mut worst, mut nks) = (0usize, 0.0f64, vec![]);
        let vocab = vocab(m);
        for &k in ks {
            let st = derive(m, k, Rows::All).unwrap();
            let cs = caches.get_or_insert_with(|| {
                // empty session: zero rows (masked) and zero states
                st.caches
                    .iter()
                    .map(|c| {
                        let n: usize = concrete(st.graph.shape(c.input), 1).iter().product();
                        vec![0.0f32; n]
                    })
                    .collect()
            });
            let step_ins: Vec<Vec<f32>> = st
                .inputs
                .iter()
                .map(|&x| match x {
                    StepInput::Pos => vec![pos as f32],
                    StepInput::New(_) => toks[pos..pos + k].iter().map(|&t| t as f32).collect(),
                    StepInput::Same(i) => w[&m.inputs[i].0].iter().map(|&v| v as f32).collect(),
                    StepInput::Cache(c) => cs[c].clone(),
                })
                .collect();
            let mut ids = st.outputs.clone();
            ids.extend(st.caches.iter().map(|c| c.updated));
            let (g, ids) = if group > 0 {
                let (g, ids, _) = st.graph.schedule_expert_groups(&ids, group, false);
                (g, ids)
            } else {
                (st.graph.clone(), ids)
            };
            let (g, outs) = g.substitute_maps(&ids);
            let (g, outs) = g.eliminate_common(&outs);
            let dp = g.to_cuda_decode(&outs, &DecodeOpts::default());
            nks.push(dp.program.kernels.len());
            let fused = dp
                .program
                .kernels
                .iter()
                .filter(|k| k.source.contains("fused delta step"))
                .count();
            if fused > 0 {
                eprintln!("  k = {k}: {fused} fused delta-step kernels");
            }
            let attend = dp
                .program
                .kernels
                .iter()
                .filter(|k| k.source.contains("fused attention rows"))
                .count();
            if attend > 0 {
                eprintln!("  k = {k}: {attend} fused attention kernels");
            }
            let got = super::run(&dp, &step_ins, &outs);
            let grown = pos + k;
            let want =
                m.g.bind(&[("T", grown)])
                    .unwrap()
                    .eval(&ins(&toks[..grown]), &[m.logits]);
            let g64: Vec<f64> = got[0].iter().map(|&x| x as f64).collect();
            worst = worst.max(rel(&g64, &want[0][pos * vocab..grown * vocab]));
            *cs = got[1..].to_vec();
            pos = grown;
        }
        (worst, nks, caches.unwrap_or_default())
    }

    /// The many-row contraction split (`split_bilinear`) on the tiny coder
    /// chunk step, thresholds at 1: the interpreter gives the same logits
    /// and caches before and after.
    #[test]
    fn split_bilinear_keeps_the_step() {
        let m = coder();
        let w = weights(&m);
        let k = 8;
        let st = derive(&m, k, Rows::All).unwrap();
        let toks: Vec<f64> = (0..k).map(|i| ((37 * i + 5) % vocab(&m)) as f64).collect();
        let ins: Vec<Vec<f64>> = st
            .inputs
            .iter()
            .map(|&x| match x {
                StepInput::Pos => vec![3.0],
                StepInput::New(_) => toks.clone(),
                StepInput::Same(i) => w[&m.inputs[i].0].clone(),
                StepInput::Cache(c) => {
                    let n: usize = concrete(st.graph.shape(st.caches[c].input), 1)
                        .iter()
                        .product();
                    (0..n).map(|j| ((j * 13 % 7) as f64 - 3.0) * 0.05).collect()
                }
            })
            .collect();
        let mut ids = st.outputs.clone();
        ids.extend(st.caches.iter().map(|c| c.updated));
        let g = st
            .graph
            .split_bilinear_min(&ids, 1, 1)
            .expect("something splits");
        let a = st.graph.eval(&ins, &ids);
        // (the factors come after their readers: evaluate in dependency order)
        let (g, gids) = g.eliminate_dead(&ids);
        let b = g.eval(&ins, &gids);
        let mut worst = 0.0f64;
        for (x, y) in a.iter().zip(&b) {
            worst = worst.max(rel(y, x));
        }
        eprintln!("split_bilinear on the tiny coder k = {k} step: rel err {worst:.2e}");
        assert!(worst < 1e-9, "{worst}");
    }

    #[test]
    fn chunked_delta_scan_on_the_cpu() {
        // the chunked delta kernel at 4 rows a chunk: the tiny coder's 5-,
        // 8- and 16-row steps cross chunk boundaries and end mid-chunk
        std::env::set_var("TANG_DELTA_CHUNK_MIN", "2");
        std::env::set_var("TANG_DELTA_CHUNK_ROWS", "4");
        let m = coder();
        for ks in [&[8usize, 8, 1, 1][..], &[16, 1, 1, 1][..], &[5, 3, 1][..]] {
            let (e, nk) = chunked_then_decode(&m, ks);
            eprintln!("coder chunked delta, chunks {ks:?}: {nk:?} kernels, logits rel err {e:.2e}");
            assert!(e < 1e-4, "{ks:?}: {e}");
        }
        std::env::remove_var("TANG_DELTA_CHUNK_MIN");
        std::env::remove_var("TANG_DELTA_CHUNK_ROWS");
    }

    #[test]
    fn chunked_prefill_then_decode_on_the_cpu() {
        for m in [qwen(), coder()] {
            for ks in [&[8usize, 8, 1, 1][..], &[16, 1, 1, 1][..], &[5, 3, 1][..]] {
                let (e, nk) = chunked_then_decode(&m, ks);
                eprintln!(
                    "{} chunks {ks:?}: {nk:?} kernels, logits rel err {e:.2e}",
                    m.name
                );
                // fused attention rows run on bf16 tensor cores
                // (`TANG_FLASH=0`: the f32 path, ≤ 1e-4)
                let tol = if m.name.starts_with("coder")
                    && std::env::var("TANG_FLASH").as_deref() != Ok("0")
                {
                    2e-2
                } else {
                    1e-4
                };
                assert!(e < tol, "{} {ks:?}: {e}", m.name);
            }
        }
    }

    /// Layer-wise prefill: the whole prompt as one step (every layer over
    /// all its tokens before the next), routed experts grouped by expert
    /// over the (token, slot) positions, gives the logits of the full
    /// prefill and the caches of 4-token chunked prefill.
    #[test]
    fn layerwise_prefill_matches_chunked_on_the_cpu() {
        let m = coder();
        let (ec, _, cc) = chunked_then_decode_grouped(&m, &[4, 4, 4, 4, 1], 0);
        for group in [0, 2] {
            let (el, nk, cl) = chunked_then_decode_grouped(&m, &[16, 1], group);
            let mut worst = 0.0f64;
            for (a, b) in cl.iter().zip(&cc) {
                let a: Vec<f64> = a.iter().map(|&x| x as f64).collect();
                let b: Vec<f64> = b.iter().map(|&x| x as f64).collect();
                worst = worst.max(rel(&a, &b));
            }
            eprintln!(
                "layer-wise k = 16 (group {group}): {nk:?} kernels, logits {el:.2e} \
                 (chunked {ec:.2e}), caches vs chunked {worst:.2e}"
            );
            assert!(el < 1e-4 && ec < 1e-4, "{el} {ec}");
            assert!(worst < 1e-4, "caches {worst}");
        }
    }
}
