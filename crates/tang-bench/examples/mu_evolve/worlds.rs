//! Deterministic novel worlds (PREREG sec. 3). Each world owns a disjoint token alphabet drawn
//! from frequent tok32k_v2 tokens and random rule tables; sequences are 257 tokens built from
//! repeated episodes; `rule[i]` marks targets (token i+1) fully determined by the rules.

pub const SEQ: usize = 256;

/// Deterministic splitmix64 RNG (same contract as backbone_bench).
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn at(seed: u64, stream: u64, step: u64) -> Self {
        let mut r = Rng(seed ^ stream.wrapping_mul(0xD1B54A32D192ED03) ^ step.wrapping_mul(0x9E3779B97F4A7C15));
        r.next();
        r
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn unif(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn normal(&mut self) -> f64 {
        let (a, b) = (self.unif().max(1e-300), self.unif());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
    pub fn perm(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        self.shuffle(&mut p);
        p
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Facts,
    CipherArith,
    Successor,
    Machine,
    Command,
    Alias,
    Trigram,
    Translate,
}

pub const DAY_KINDS: [Kind; 9] = [
    Kind::Facts,
    Kind::CipherArith,
    Kind::Successor,
    Kind::Machine,
    Kind::Command,
    Kind::Alias,
    Kind::Trigram,
    Kind::Translate,
    Kind::Facts, // D9: same type as D1, fresh tables + alphabet
];

impl Kind {
    pub fn n_tokens(self) -> usize {
        match self {
            Kind::Facts => 32 + 4 + 16 + 1,
            Kind::CipherArith => 8 + 2,
            Kind::Successor => 24 + 2,
            Kind::Machine => 6 + 6,
            Kind::Command => 24 + 32 + 1,
            Kind::Alias => 24 + 24 + 4,
            Kind::Trigram => 6 + 1,
            Kind::Translate => 32 + 32 + 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Facts => "facts",
            Kind::CipherArith => "cipher_arith",
            Kind::Successor => "successor",
            Kind::Machine => "machine",
            Kind::Command => "command",
            Kind::Alias => "alias",
            Kind::Trigram => "trigram",
            Kind::Translate => "translate",
        }
    }
}

#[derive(Clone)]
pub struct World {
    pub kind: Kind,
    pub toks: Vec<u16>,
    /// Output alphabet (indices into `toks`) used for observation noise.
    pub out_alpha: Vec<usize>,
    /// Rule tables (meaning depends on kind).
    pub t1: Vec<usize>,
    pub t2: Vec<usize>,
}

pub struct Seq {
    /// 257 observed tokens (noisy in waking streams).
    pub obs: Vec<u16>,
    /// 257 clean tokens.
    pub clean: Vec<u16>,
    /// 256 flags: target i (token i+1) is a rule position.
    pub rule: Vec<bool>,
}

struct Builder<'a> {
    w: &'a World,
    rng: &'a mut Rng,
    noise: f64,
    obs: Vec<u16>,
    clean: Vec<u16>,
    rule_tok: Vec<bool>,
}

impl Builder<'_> {
    /// Push token index `i` (into `w.toks`); `rule` = determined by the rules.
    fn push(&mut self, i: usize, rule: bool) {
        let c = self.w.toks[i];
        let o = if rule && self.rng.unif() < self.noise {
            self.w.toks[self.w.out_alpha[self.rng.below(self.w.out_alpha.len())]]
        } else {
            c
        };
        self.obs.push(o);
        self.clean.push(c);
        self.rule_tok.push(rule);
    }
    fn full(&self) -> bool {
        self.obs.len() >= SEQ + 1
    }
}

impl World {
    pub fn new(kind: Kind, toks: Vec<u16>, rng: &mut Rng) -> Self {
        assert_eq!(toks.len(), kind.n_tokens());
        let (out_alpha, t1, t2): (Vec<usize>, Vec<usize>, Vec<usize>) = match kind {
            // toks: ent 0..32, rel 32..36, val 36..52, SEP 52; t1[e*4+r] = value index 0..16
            Kind::Facts => ((36..52).collect(), (0..128).map(|_| rng.below(16)).collect(), vec![]),
            // toks: digits 0..8 (digit k = toks[perm[k]]), EQ 8, SEP 9; t1 = perm
            Kind::CipherArith => ((0..8).collect(), rng.perm(8), vec![]),
            // toks: sym 0..24, START 24, END 25; t1 = cycle successor table
            Kind::Successor => {
                let p = rng.perm(24);
                let mut succ = vec![0; 24];
                for i in 0..24 {
                    succ[p[i]] = p[(i + 1) % 24];
                }
                ((0..24).collect(), succ, vec![])
            }
            // toks: actions 0..6, obs 6..12; t1[s*6+a] = next state; obs(s) = 6 + perm[s]
            Kind::Machine => ((6..12).collect(), (0..36).map(|_| rng.below(6)).collect(), rng.perm(6)),
            // toks: cmd 0..24, resp 24..56, SEP 56; t1[c*2+k] = resp index 0..32
            Kind::Command => ((24..56).collect(), (0..48).map(|_| rng.below(32)).collect(), vec![]),
            // toks: names 0..24, aliases 24..48, NM 48, AL 49, IS 50, SEP 51; t1[name] = alias idx
            Kind::Alias => ((0..48).collect(), rng.perm(24), vec![]),
            // toks: sym 0..6, SEP 6; t1[a*6+b] = next
            Kind::Trigram => ((0..6).collect(), (0..36).map(|_| rng.below(6)).collect(), vec![]),
            // toks: src 0..32, tgt 32..64, ARROW 64, BAR 65; t1 = perm
            Kind::Translate => ((32..64).collect(), rng.perm(32), vec![]),
        };
        World { kind, toks, out_alpha, t1, t2 }
    }

    pub fn gen(&self, rng: &mut Rng, noise: f64) -> Seq {
        let mut b = Builder { w: self, rng, noise, obs: Vec::new(), clean: Vec::new(), rule_tok: Vec::new() };
        match self.kind {
            Kind::Facts => {
                while !b.full() {
                    let e = b.rng.below(32);
                    let r = b.rng.below(4);
                    b.push(e, false);
                    b.push(32 + r, false);
                    b.push(36 + self.t1[e * 4 + r], true);
                    b.push(52, false);
                }
            }
            Kind::CipherArith => {
                while !b.full() {
                    let (x, y) = (b.rng.below(8), b.rng.below(8));
                    b.push(self.t1[x], false);
                    b.push(self.t1[y], false);
                    b.push(8, false);
                    b.push(self.t1[(x + y) % 8], true);
                    b.push(9, false);
                }
            }
            Kind::Successor => {
                while !b.full() {
                    b.push(24, false);
                    let mut s = b.rng.below(24);
                    b.push(s, false);
                    for _ in 0..5 {
                        s = self.t1[s];
                        b.push(s, true);
                    }
                    b.push(25, false);
                }
            }
            Kind::Machine => {
                let mut s = b.rng.below(6);
                b.push(6 + self.t2[s], false);
                while !b.full() {
                    let a = b.rng.below(6);
                    b.push(a, false);
                    s = self.t1[s * 6 + a];
                    b.push(6 + self.t2[s], true);
                }
            }
            Kind::Command => {
                while !b.full() {
                    let c = b.rng.below(24);
                    b.push(c, false);
                    b.push(24 + self.t1[c * 2], true);
                    b.push(24 + self.t1[c * 2 + 1], true);
                    b.push(56, false);
                }
            }
            Kind::Alias => {
                while !b.full() {
                    let n = b.rng.below(24);
                    if b.rng.unif() < 0.5 {
                        b.push(48, false);
                        b.push(n, false);
                        b.push(50, false);
                        b.push(24 + self.t1[n], true);
                    } else {
                        b.push(49, false);
                        b.push(24 + self.t1[n], false);
                        b.push(50, false);
                        b.push(n, true);
                    }
                    b.push(51, false);
                }
            }
            Kind::Trigram => {
                while !b.full() {
                    let (mut x, mut y) = (b.rng.below(6), b.rng.below(6));
                    b.push(x, false);
                    b.push(y, false);
                    for _ in 0..6 {
                        let z = self.t1[x * 6 + y];
                        b.push(z, true);
                        x = y;
                        y = z;
                    }
                    b.push(6, false);
                }
            }
            Kind::Translate => {
                while !b.full() {
                    let ws = [b.rng.below(32), b.rng.below(32), b.rng.below(32)];
                    for &w in &ws {
                        b.push(w, false);
                    }
                    b.push(64, false);
                    for &w in &ws {
                        b.push(32 + self.t1[w], true);
                    }
                    b.push(65, false);
                }
            }
        }
        let mut obs = b.obs;
        let mut clean = b.clean;
        let mut rule_tok = b.rule_tok;
        obs.truncate(SEQ + 1);
        clean.truncate(SEQ + 1);
        rule_tok.truncate(SEQ + 1);
        Seq { obs, clean, rule: rule_tok[1..].to_vec() }
    }
}

/// Build the 9 worlds (D1..D9) of a seed from a frequency-ranked token pool.
pub fn make_worlds(seed: u64, pool: &[u16]) -> Vec<World> {
    let mut rng = Rng::at(seed, 0x3011D, 0);
    let mut p = pool.to_vec();
    rng.shuffle(&mut p);
    let mut off = 0;
    DAY_KINDS
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let n = k.n_tokens();
            let toks = p[off..off + n].to_vec();
            off += n;
            let mut trng = Rng::at(seed, 0x7AB1E, i as u64);
            World::new(k, toks, &mut trng)
        })
        .collect()
}
