//! Attention with learned per-fiber query/key maps, forward only (the
//! SpinBlock v2 evaluation graph), with and without an output map: the CUDA
//! lowering against the f64 interpreter. Skipped without a CUDA device.
//!
//! Regression: the scores `Σ_n q·k` are staged and their reduce loop split
//! over lanes from 16 terms; `q` and `k` are reductions too, and expanding
//! them consumed the lane split, so every lane summed the whole range and
//! the fold counted it once per lane.

use tang::Scalar;
use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
use tang_gpu::program::{Program, Runtime};

fn arg(src: TensorId, rank: usize, dims: &[usize]) -> Arg {
    Arg {
        src,
        view: View {
            forms: dims.iter().map(|&d| Form::unit(rank, d)).collect(),
            guard: false,
            gather: None,
        },
    }
}

/// `out[b, t, f, i] = Σ_j x[b, t, f, j]·w[f, i, j]`.
fn fiber_linear(g: &mut TensorGraph, x: TensorId, w: TensorId, s: &[usize; 4]) -> TensorId {
    let args = vec![arg(x, 5, &[0, 1, 2, 4]), arg(w, 5, &[2, 3, 4])];
    g.comp(s, &[s[3]], args, Some(Monoid::sum()), |v| vec![v[0] * v[1]]).unwrap()
}

/// rel_l2 of the lowered program against the interpreter.
fn run(rt: &Runtime, n: usize, qk: bool, omap: bool) -> f64 {
    let (b, t, f) = (2usize, 32usize, 4usize);
    let d = f * n;
    let p4 = [b, t, f, n];
    let sp = [b, f, t, t];
    let mut g = TensorGraph::new();
    let x = g.input(&p4);
    let wq = g.input(&[f, n, n]);
    let wk = g.input(&[f, n, n]);
    let wo = g.input(&[d, d]);
    let (q, k) = if qk { (fiber_linear(&mut g, x, wq, &p4), fiber_linear(&mut g, x, wk, &p4)) } else { (x, x) };
    // scores over (b, f, i, j)
    let dot = g
        .comp(&sp, &[n], vec![arg(q, 5, &[0, 2, 1, 4]), arg(k, 5, &[0, 3, 1, 4])], Some(Monoid::sum()), |v| {
            vec![v[0] * v[1]]
        })
        .unwrap();
    let m = g.reduce(dot, 3, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &sp).unwrap();
    let p = g.map(&[dot, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(p, 3, Monoid::sum()).unwrap();
    let o = g
        .comp(&p4, &[t], vec![arg(p, 5, &[0, 2, 1, 4]), arg(x, 5, &[0, 4, 2, 3])], Some(Monoid::sum()), |v| {
            vec![v[0] * v[1]]
        })
        .unwrap();
    // the reduce keeps its dimension at length 1
    let mut larg = arg(l, 4, &[0, 2, 1]);
    larg.view.forms.push(Form::constant(4, 0));
    let mu = g
        .comp(&p4, &[], vec![arg(o, 4, &[0, 1, 2, 3]), larg], None, |v| vec![v[0] / v[1]])
        .unwrap();
    let out = if omap {
        let m3 = g.reshape(mu, &[b, t, d]).unwrap();
        let y = g
            .comp(&[b, t, d], &[d], vec![arg(m3, 4, &[0, 1, 3]), arg(wo, 4, &[2, 3])], Some(Monoid::sum()), |v| {
                vec![v[0] * v[1]]
            })
            .unwrap();
        g.reshape(y, &p4).unwrap()
    } else {
        mu
    };
    let mut s = 4242u64;
    let mut rnd = |scale: f64| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0 * scale
    };
    let eye = |rows: usize, n: usize, rnd: &mut dyn FnMut(f64) -> f64| -> Vec<f64> {
        (0..rows * n * n).map(|i| if (i / n) % n == i % n { 1.0 + rnd(0.3) } else { rnd(0.3) }).collect()
    };
    let xv: Vec<f64> = (0..b * t * d).map(|_| rnd(0.5)).collect();
    let ins = vec![xv, eye(f, n, &mut rnd), eye(f, n, &mut rnd), eye(1, d, &mut rnd)];
    let want = g.eval(&ins, &[out]).remove(0);
    let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let in32: Vec<Vec<f32>> = ins.iter().map(|v| f32s(v)).collect();
    let refs: Vec<&[f32]> = in32.iter().map(|v| v.as_slice()).collect();
    // the example trainers' pipeline
    let (cg, couts) = {
        let (g, o) = g.stabilize_softmax(&[out]);
        let (g, o) = g.substitute_maps(&o);
        let (g, o) = g.eliminate_common(&o);
        let (g, o) = g.merge_siblings(&o);
        let (g, o) = g.relayout(&o);
        let (g, o) = g.merge_reduce_dims(&o);
        let (mut g, o) = g.split_reduce_dims(&o);
        g.schedule_auto(&o);
        (g, o)
    };
    let prog = Program::new(rt, cg.to_cuda_with(&couts, false), &refs);
    prog.run(rt);
    let got = prog.read(rt, couts[0]);
    tang_verify::stat(&got, &f32s(&want), 1e-3).rel_l2 as f64
}

#[test]
fn projected_scores_with_an_output_map_match_the_interpreter() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), tang_gpu::program::BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    let mut worst = 0.0f64;
    for n in [8usize, 16, 18] {
        for (qk, omap) in [(false, false), (true, false), (false, true), (true, true)] {
            let e = run(&rt, n, qk, omap);
            eprintln!("fiber width {n} qk {qk} omap {omap}: rel_l2 {e:.2e}");
            worst = worst.max(e);
        }
    }
    assert!(worst < 1e-4, "worst rel_l2 {worst}");
}
