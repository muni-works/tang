//! Finite automata for part A (`TASK=fsm`): explicit cascades and random
//! machines, with the type of the transition monoid computed.
use super::*;

const S3: [[usize; 3]; 6] = [[0, 1, 2], [1, 0, 2], [0, 2, 1], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

fn unif(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn pick(rng: &mut Rng, n: u64) -> usize {
    ((rng.next_u64() >> 33) % n) as usize
}

/// `delta[symbol][state]`, start state 0; the target at every position is
/// the state after that prefix.
pub struct Fsm {
    pub n: usize,
    pub delta: Vec<Vec<usize>>,
    pub kind: String,
    pub monoid: usize,
    pub monoid_complete: bool,
    pub reachable: usize,
}

fn is_perm(m: &[usize]) -> bool {
    let mut seen = vec![false; m.len()];
    m.iter().all(|&v| !std::mem::replace(&mut seen[v], true))
}

/// `m^n == m^(n+1)`: no cycle longer than 1 (the cyclic semigroup of `m`
/// has a trivial group).
fn aperiodic_map(m: &[usize]) -> bool {
    let n = m.len();
    (0..n).all(|s| {
        let mut x = s;
        for _ in 0..n {
            x = m[x];
        }
        m[x] == x
    })
}

impl Fsm {
    fn finish(delta: Vec<Vec<usize>>) -> Self {
        let n = delta[0].len();
        // transition monoid by closure (capped)
        let cap = 20000;
        let mut seen: std::collections::HashSet<Vec<usize>> = delta.iter().cloned().collect();
        let mut queue: Vec<Vec<usize>> = seen.iter().cloned().collect();
        let mut all_aper = true;
        let mut complete = true;
        'outer: while let Some(m) = queue.pop() {
            all_aper &= aperiodic_map(&m);
            for g in &delta {
                let c: Vec<usize> = m.iter().map(|&x| g[x]).collect();
                if seen.len() >= cap {
                    complete = false;
                    break 'outer;
                }
                if seen.insert(c.clone()) {
                    queue.push(c);
                }
            }
        }
        let kind = if delta.iter().all(|m| is_perm(m)) {
            "group"
        } else if !all_aper {
            "mixed"
        } else if complete {
            "aperiodic"
        } else {
            "aperiodic?"
        };
        let mut reach = vec![false; n];
        let mut st = vec![0usize];
        reach[0] = true;
        while let Some(x) = st.pop() {
            for g in &delta {
                if !std::mem::replace(&mut reach[g[x]], true) {
                    st.push(g[x]);
                }
            }
        }
        Self {
            n,
            delta,
            kind: kind.into(),
            monoid: seen.len(),
            monoid_complete: complete,
            reachable: reach.iter().filter(|r| **r).count(),
        }
    }

    /// `FSM=gc|cc|s3r|rp` (explicit cascades) or `rand` with `FSM_N`, `FSM_K`,
    /// `FSM_TYPE=group|aper|mixed|any`, machine seed `seed`.
    pub fn build(name: &str, seed: u64) -> Self {
        let delta: Vec<Vec<usize>> = match name {
            // flip-flop gating a mod-5 counter: state g·5 + c; ON, OFF, INC (c += g)
            "gc" => vec![
                (0..10).map(|s| 5 + s % 5).collect(),
                (0..10).map(|s| s % 5).collect(),
                (0..10).map(|s| (s / 5) * 5 + (s % 5 + s / 5) % 5).collect(),
            ],
            // counter on a counter: state a·5 + b; A (a += 1 mod 3), B (b += a mod 5)
            "cc" => vec![
                (0..15).map(|s| ((s / 5 + 1) % 3) * 5 + s % 5).collect(),
                (0..15).map(|s| (s / 5) * 5 + (s % 5 + s / 5) % 5).collect(),
            ],
            // S3 with a reset to the identity
            "s3r" => {
                let mul = |a: usize| -> Vec<usize> {
                    (0..6)
                        .map(|s| {
                            let mut e = S3[s];
                            e.swap(a, a + 1);
                            S3.iter().position(|x| *x == e).unwrap()
                        })
                        .collect()
                };
                vec![mul(0), mul(1), vec![0; 6]]
            }
            // last-seen register r ∈ 0..3 choosing the permutation APPLY performs
            // on p ∈ S3: state r·6 + p; W0, W1, W2, APPLY (gen = (01), (12), (012))
            "rp" => {
                let apply = |p: usize, r: usize| -> usize {
                    let mut e = S3[p];
                    match r {
                        0 => e.swap(0, 1),
                        1 => e.swap(1, 2),
                        _ => e = [e[1], e[2], e[0]],
                    }
                    S3.iter().position(|x| *x == e).unwrap()
                };
                let mut d: Vec<Vec<usize>> = (0..3)
                    .map(|w| (0..18).map(|s| w * 6 + s % 6).collect())
                    .collect();
                d.push((0..18).map(|s| (s / 6) * 6 + apply(s % 6, s / 6)).collect());
                d
            }
            "rand" => {
                let n: usize = env_or("FSM_N", 8);
                let k: usize = env_or("FSM_K", 3);
                let ty = std::env::var("FSM_TYPE").unwrap_or_else(|_| "mixed".into());
                let mut rng = Rng::new(77_000 + seed * 131 + n as u64);
                let perm = |rng: &mut Rng| -> Vec<usize> {
                    let mut p: Vec<usize> = (0..n).collect();
                    for i in (1..n).rev() {
                        p.swap(i, pick(rng, i as u64 + 1));
                    }
                    p
                };
                let any = |rng: &mut Rng| -> Vec<usize> {
                    (0..n).map(|_| pick(rng, n as u64)).collect()
                };
                let mono = |rng: &mut Rng| -> Vec<usize> {
                    let mut m: Vec<usize> = (0..n).map(|_| pick(rng, n as u64)).collect();
                    m.sort();
                    m
                };
                let konst = |rng: &mut Rng| -> Vec<usize> { vec![pick(rng, n as u64); n] };
                loop {
                    let d: Vec<Vec<usize>> = (0..k)
                        .map(|a| match ty.as_str() {
                            "group" => perm(&mut rng),
                            "aper" => {
                                if a == 0 {
                                    konst(&mut rng)
                                } else {
                                    mono(&mut rng)
                                }
                            }
                            "mixed" => {
                                if a == 0 {
                                    perm(&mut rng)
                                } else if a == k - 1 {
                                    konst(&mut rng)
                                } else if unif(&mut rng) < 0.5 {
                                    perm(&mut rng)
                                } else {
                                    any(&mut rng)
                                }
                            }
                            _ => any(&mut rng),
                        })
                        .collect();
                    let m = Fsm::finish(d);
                    let want = match ty.as_str() {
                        "group" => "group",
                        "aper" => "aperiodic",
                        "mixed" => "mixed",
                        _ => "",
                    };
                    // every state reachable for the typed machines, so n is the real size
                    if want.is_empty() || (m.kind.starts_with(want) && m.reachable == n) {
                        return m;
                    }
                }
            }
            _ => panic!("FSM=gc|cc|s3r|rp|rand"),
        };
        Fsm::finish(delta)
    }

    /// (tokens, states) of one random string.
    pub fn sample(&self, rng: &mut Rng, len: usize) -> (Vec<f32>, Vec<f32>) {
        let k = self.delta.len() as u64;
        let mut s = 0usize;
        let (mut x, mut y) = (vec![0.0f32; len], vec![0.0f32; len]);
        for i in 0..len {
            let a = pick(rng, k);
            s = self.delta[a][s];
            x[i] = a as f32;
            y[i] = s as f32;
        }
        (x, y)
    }
}
