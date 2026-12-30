//! Spherical codebooks for the `states` thread: constant tables `[K, n]`
//! of unit vectors (row-major), and the size of every code in bits.
use tang_train::Rng;

/// `LM_Q` names, in `SpinOpts::q` order.
pub const NAMES: [&str; 9] = ["none", "sign", "tern", "dn", "e8", "e8x2", "rand", "learn", "zn"];

/// The E8 vectors of squared norm in `norms` (2 → 240 roots, 4 → 2160),
/// scaled to unit length. E8 = D8 ∪ (D8 + ½·1): all-integer or
/// all-half-integer coordinates with an even coordinate sum.
pub fn e8_shells(norms: &[i64]) -> Vec<f64> {
    let mut out = Vec::new();
    // coordinates in units of 1/2: integer vectors use even entries, the coset odd ones
    for (vals, _) in [([-4i64, -2, 0, 2, 4], 0), ([-3, -1, 1, 3, 99], 1)] {
        let vals: Vec<i64> = vals.iter().copied().filter(|v| *v != 99).collect();
        let m = vals.len();
        let mut idx = [0usize; 8];
        loop {
            let v: Vec<i64> = idx.iter().map(|&i| vals[i]).collect();
            let sq: i64 = v.iter().map(|x| x * x).sum(); // 4·|x|²
            let sum: i64 = v.iter().sum(); // 2·Σx
            if sum.rem_euclid(4) == 0 && norms.iter().any(|n| 4 * n == sq) {
                let r = (sq as f64).sqrt();
                out.extend(v.iter().map(|&x| x as f64 / r));
            }
            let mut d = 0;
            while d < 8 {
                idx[d] += 1;
                if idx[d] < m {
                    break;
                }
                idx[d] = 0;
                d += 1;
            }
            if d == 8 {
                break;
            }
        }
    }
    out
}

/// `k` random unit vectors of dim `n` (the fixed random code and the start of the learned one).
pub fn sphere(k: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(k * n);
    for _ in 0..k {
        let v: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let r = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        out.extend(v.iter().map(|x| x / r));
    }
    out
}

/// The constant table of code `q` (None for closed-form and learned codes).
pub fn table(q: usize, k: usize, n: usize) -> Option<Vec<f64>> {
    match q {
        4 => {
            assert_eq!(n, 8, "E8 needs fiber dim 8");
            Some(e8_shells(&[2]))
        }
        5 => {
            assert_eq!(n, 8, "E8 needs fiber dim 8");
            Some(e8_shells(&[2, 4]))
        }
        6 => Some(sphere(k, n, 7001)),
        _ => None,
    }
}

/// Points of code `q` on S^{n-1}.
pub fn size(q: usize, k: usize, n: usize, qs: f64) -> f64 {
    match q {
        8 => zn_size(n, qs),
        1 => 2f64.powi(n as i32),
        2 => 3f64.powi(n as i32) - 1.0,
        3 => (2 * n * (n - 1)) as f64,
        4 => 240.0,
        5 => 2400.0,
        6 | 7 => k as f64,
        _ => f64::INFINITY,
    }
}

/// Number of integer vectors `z` with `z = round(s·x)` for some unit `x`
/// (the box around `z` meets the sphere of radius `s`): the size of the
/// `zn` code before renormalising (an upper bound on its distinct points).
pub fn zn_size(n: usize, s: f64) -> f64 {
    use std::collections::HashMap;
    let lim = (4.0 * s * s).floor() as i64; // 4·s²
    let zmax = (s + 1.0).ceil() as i64;
    // key: (4·Σ max(|z|−½,0)², 4·Σ (|z|+½)² capped at lim+1)
    let mut cur: HashMap<(i64, i64), f64> = HashMap::new();
    cur.insert((0, 0), 1.0);
    for _ in 0..n {
        let mut next: HashMap<(i64, i64), f64> = HashMap::new();
        for (&(lo, hi), &c) in &cur {
            for z in -zmax..=zmax {
                let a = z.abs();
                let dlo = if a == 0 { 0 } else { (2 * a - 1) * (2 * a - 1) };
                let dhi = (2 * a + 1) * (2 * a + 1);
                let nlo = lo + dlo;
                if nlo > lim {
                    continue;
                }
                let nhi = (hi + dhi).min(lim + 1);
                *next.entry((nlo, nhi)).or_insert(0.0) += c;
            }
        }
        cur = next;
    }
    cur.iter()
        .filter(|(&(lo, hi), _)| (lo as f64) <= 4.0 * s * s && (hi as f64) >= 4.0 * s * s)
        .map(|(_, c)| c)
        .sum()
}
