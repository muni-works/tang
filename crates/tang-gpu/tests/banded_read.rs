//! Banded reads: keys padded in front with a guarded shift, then read at
//! `i − k + pad` (two coordinates, one with coefficient −1) in a score sum,
//! in a weighted sum over the band, and in a softmax attention over the
//! band whose scores add a per-key sum. In the tiled kernel that sum is
//! staged per chunk and must be computed only where the key exists (its own
//! reads are unchecked). All three match the f64 interpreter. Skipped
//! without CUDA.

use tang::Scalar;
use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
use tang_gpu::program::{BackendKind, Program, Runtime};

fn arg(src: TensorId, forms: Vec<Form>, guard: bool) -> Arg {
    Arg { src, view: View { forms, guard, gather: None } }
}

fn back(rank: usize, i: usize, k: usize, c: i64) -> Form {
    let mut f = Form::constant(rank, c);
    f.coefs[i] = 1;
    f.coefs[k] = -1;
    f
}

#[test]
fn a_band_reads_padded_keys_at_i_minus_k() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    let (b, t, w, n) = (16usize, 128usize, 64usize, 18usize);
    let pad = w as i64 - 1;
    let tp = t + w - 1;
    let mut g = TensorGraph::new();
    let q = g.input(&[b, t, n]);
    // the keys come through a reshape to groups of 2, of which the first is read
    let x4 = g.input(&[b, t, 2 * n]);
    let x5 = g.reshape(x4, &[b, t, 2, n]).unwrap();
    let pr = g.input(&[b, t, w]);
    let u = |r, d| Form::unit(r, d);
    let mut shift = Form::constant(3, -pad);
    shift.coefs[1] = 1;
    let p = g
        .comp(&[b, tp, n], &[], vec![arg(x5, vec![u(3, 0), shift, Form::constant(3, 0), u(3, 2)], true)], None, |a| vec![a[0]])
        .unwrap();
    let dot = g
        .comp(
            &[b, t, w],
            &[n],
            vec![
                arg(q, vec![u(4, 0), u(4, 1), u(4, 3)], false),
                arg(p, vec![u(4, 0), back(4, 1, 2, pad), u(4, 3)], false),
            ],
            Some(Monoid::sum()),
            |a| vec![a[0] * a[1]],
        )
        .unwrap();
    let o = g
        .comp(
            &[b, t, n],
            &[w],
            vec![
                arg(pr, vec![u(4, 0), u(4, 1), u(4, 3)], false),
                arg(p, vec![u(4, 0), back(4, 1, 3, pad), u(4, 2)], false),
            ],
            Some(Monoid::sum()),
            |a| vec![a[0] * a[1]],
        )
        .unwrap();
    // attention over the band: scores with a per-key term that is itself a
    // sum (`sal`), read behind the padding; softmax; weighted sum of values.
    // The tiled lowering stages `sal` per chunk and computes it only in range.
    let sw = g.input(&[n]);
    let sal = g
        .comp(
            &[b, t],
            &[n],
            vec![arg(sw, vec![u(3, 2)], false), arg(x5, vec![u(3, 0), u(3, 1), Form::constant(3, 0), u(3, 2)], false)],
            Some(Monoid::sum()),
            |a| vec![a[0] * a[1]],
        )
        .unwrap();
    let mut shift2 = Form::constant(2, -pad);
    shift2.coefs[1] = 1;
    let salp = g.comp(&[b, tp], &[], vec![arg(sal, vec![u(2, 0), shift2], true)], None, |a| vec![a[0]]).unwrap();
    let masked = g
        .comp(
            &[b, t, w],
            &[],
            vec![
                arg(dot, vec![u(3, 0), u(3, 1), u(3, 2)], false),
                arg(salp, vec![u(3, 0), back(3, 1, 2, pad)], false),
            ],
            None,
            |a| vec![a[0] + a[1]],
        )
        .unwrap();
    let m = g.reduce(masked, 2, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &[b, t, w]).unwrap();
    let pe = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(pe, 2, Monoid::sum()).unwrap();
    let att = g
        .comp(
            &[b, t, n],
            &[w],
            vec![
                arg(pe, vec![u(4, 0), u(4, 1), u(4, 3)], false),
                arg(p, vec![u(4, 0), back(4, 1, 3, pad), u(4, 2)], false),
            ],
            Some(Monoid::sum()),
            |a| vec![a[0] * a[1]],
        )
        .unwrap();
    let att = g
        .comp(
            &[b, t, n],
            &[],
            vec![arg(att, vec![u(3, 0), u(3, 1), u(3, 2)], false), arg(l, vec![u(3, 0), u(3, 1), Form::constant(3, 0)], false)],
            None,
            |a| vec![a[0] / a[1]],
        )
        .unwrap();
    let mut s = 5u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let qv: Vec<f64> = (0..b * t * n).map(|_| rnd()).collect();
    let xv: Vec<f64> = (0..b * t * 2 * n).map(|_| rnd()).collect();
    let pv: Vec<f64> = (0..b * t * w).map(|_| rnd()).collect();
    let sv: Vec<f64> = (0..n).map(|_| rnd()).collect();
    let want = g.eval(&[qv.clone(), xv.clone(), pv.clone(), sv.clone()], &[dot, o, att]);
    let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let ins = [f32s(&qv), f32s(&xv), f32s(&pv), f32s(&sv)];
    let refs: Vec<&[f32]> = ins.iter().map(|v| v.as_slice()).collect();
    // the pipeline of a model step: maps inlined into their readers, plain f32 kernels
    let (cg, outs) = g.stabilize_softmax(&[dot, o, att]);
    let (cg, outs) = cg.substitute_maps(&outs);
    let (cg, outs) = cg.eliminate_common(&outs);
    let (cg, outs) = cg.merge_siblings(&outs);
    let (cg, outs) = cg.relayout(&outs);
    let (cg, outs) = cg.merge_reduce_dims(&outs);
    let (mut cg, outs) = cg.split_reduce_dims(&outs);
    cg.schedule_auto(&outs);
    let prog = Program::new(&rt, cg.to_cuda_with(&outs, false), &refs);
    // the per-key sum is staged per chunk, and computed only where the key exists
    let staged: Vec<&str> = prog
        .program
        .kernels
        .iter()
        .map(|k| k.source.as_str())
        .filter(|s| s.contains("cstage_"))
        .collect();
    assert_eq!(staged.len(), 1, "the attention kernel stages its per-key sum");
    assert!(
        staged[0]
            .lines()
            .any(|l| l.trim_start().starts_with("if (") && l.contains("-1 * (int)(chunk)")),
        "the staged sum is computed without a range check on the key position"
    );
    prog.run(&rt);
    let (dot, o, att) = (outs[0], outs[1], outs[2]);
    for (name, id, want) in [("dot", dot, &want[0]), ("o", o, &want[1]), ("att", att, &want[2])] {
        let st = tang_verify::stat(&prog.read(&rt, id), &f32s(want), 1e-3);
        assert_eq!(st.nonfinite_gpu, 0, "{name}");
        assert!(st.rel_l2 < 1e-5, "{name}: rel_l2 {}", st.rel_l2);
    }
}
