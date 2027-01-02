//! Puzzle data for the `puzzle` harness: Sudoku (generator + exact solver,
//! any box shape), shortest-path mazes (BFS), and the public Sudoku-Extreme CSV.
use tang_train::Rng;

#[derive(Clone)]
pub struct Puzzle {
    /// input tokens per cell
    pub x: Vec<u8>,
    /// target class per cell
    pub y: Vec<u8>,
    /// difficulty (Sudoku: guess nodes of the MRV solver, or the public rating; maze: path length)
    pub diff: u32,
}

pub fn rnd(rng: &mut Rng, n: usize) -> usize {
    ((rng.next_u64() >> 33) as usize) % n
}

pub fn shuffle<T>(rng: &mut Rng, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        v.swap(i, rnd(rng, i + 1));
    }
}

pub fn hash(p: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in p {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ─── Sudoku ────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
pub struct Geo {
    pub bh: usize,
    pub bw: usize,
}

impl Geo {
    pub fn n(&self) -> usize {
        self.bh * self.bw
    }
    pub fn boxid(&self, r: usize, c: usize) -> usize {
        (r / self.bh) * self.bh + c / self.bw
    }
}

struct Solver {
    geo: Geo,
    grid: Vec<u8>,
    rows: Vec<u32>,
    cols: Vec<u32>,
    boxes: Vec<u32>,
    count: usize,
    limit: usize,
    guesses: u32,
    first: Option<Vec<u8>>,
    /// candidate order per call (None = ascending)
    rng: Option<Rng>,
}

impl Solver {
    fn new(geo: Geo, grid: &[u8], limit: usize, rng: Option<Rng>) -> Option<Self> {
        let n = geo.n();
        let mut s = Solver {
            geo,
            grid: grid.to_vec(),
            rows: vec![0; n],
            cols: vec![0; n],
            boxes: vec![0; n],
            count: 0,
            limit,
            guesses: 0,
            first: None,
            rng,
        };
        for i in 0..n * n {
            let v = grid[i];
            if v > 0 {
                let (r, c) = (i / n, i % n);
                let bit = 1u32 << v;
                let b = geo.boxid(r, c);
                if (s.rows[r] | s.cols[c] | s.boxes[b]) & bit != 0 {
                    return None;
                }
                s.rows[r] |= bit;
                s.cols[c] |= bit;
                s.boxes[b] |= bit;
            }
        }
        Some(s)
    }

    /// MRV backtracking; a cell with one candidate is filled without counting a guess.
    fn go(&mut self) {
        let n = self.geo.n();
        let full = ((1u32 << (n + 1)) - 1) & !1;
        let (mut best, mut best_c, mut best_m) = (usize::MAX, 99u32, 0u32);
        for i in 0..n * n {
            if self.grid[i] == 0 {
                let (r, c) = (i / n, i % n);
                let m = full & !(self.rows[r] | self.cols[c] | self.boxes[self.geo.boxid(r, c)]);
                let k = m.count_ones();
                if k < best_c {
                    (best, best_c, best_m) = (i, k, m);
                    if k <= 1 {
                        break;
                    }
                }
            }
        }
        if best == usize::MAX {
            self.count += 1;
            if self.first.is_none() {
                self.first = Some(self.grid.clone());
            }
            return;
        }
        if best_c == 0 {
            return;
        }
        if best_c > 1 && self.count == 0 {
            self.guesses += 1;
        }
        let mut cand: Vec<u8> = (1..=n as u8).filter(|v| best_m >> v & 1 == 1).collect();
        if let Some(rng) = self.rng.as_mut() {
            shuffle(rng, &mut cand);
        }
        let (r, c) = (best / n, best % n);
        let b = self.geo.boxid(r, c);
        for v in cand {
            let bit = 1u32 << v;
            self.grid[best] = v;
            self.rows[r] |= bit;
            self.cols[c] |= bit;
            self.boxes[b] |= bit;
            self.go();
            self.grid[best] = 0;
            self.rows[r] &= !bit;
            self.cols[c] &= !bit;
            self.boxes[b] &= !bit;
            if self.count >= self.limit {
                return;
            }
        }
    }
}

/// `(solutions up to limit, guess nodes until the first solution, first solution)`.
pub fn solve(geo: Geo, grid: &[u8], limit: usize) -> (usize, u32, Option<Vec<u8>>) {
    match Solver::new(geo, grid, limit, None) {
        None => (0, 0, None),
        Some(mut s) => {
            s.go();
            (s.count, s.guesses, s.first)
        }
    }
}

/// A unique-solution puzzle: random full grid, then cells removed in random
/// order while the solution stays unique, down to `givens` (0 = minimal).
pub fn sudoku_gen(geo: Geo, rng: &mut Rng, givens: usize) -> Puzzle {
    let n = geo.n();
    let seed = rng.next_u64() >> 11;
    let mut s = Solver::new(geo, &vec![0; n * n], 1, Some(Rng::new(seed))).unwrap();
    s.go();
    let sol = s.first.unwrap();
    let mut grid = sol.clone();
    let mut order: Vec<usize> = (0..n * n).collect();
    shuffle(rng, &mut order);
    let mut left = n * n;
    for i in order {
        if left <= givens {
            break;
        }
        let v = grid[i];
        grid[i] = 0;
        if solve(geo, &grid, 2).0 == 1 {
            left -= 1;
        } else {
            grid[i] = v;
        }
    }
    let diff = solve(geo, &grid, 1).1;
    Puzzle { x: grid, y: sol, diff }
}

/// A rule-preserving shuffle: digit relabelling, rows within bands, bands,
/// columns within stacks, stacks, and a transpose when boxes are square.
pub fn sudoku_aug(geo: Geo, rng: &mut Rng, p: &Puzzle) -> Puzzle {
    let n = geo.n();
    let mut digit: Vec<u8> = (1..=n as u8).collect();
    shuffle(rng, &mut digit);
    let perm = |rng: &mut Rng, block: usize, blocks: usize| -> Vec<usize> {
        let mut bands: Vec<usize> = (0..blocks).collect();
        shuffle(rng, &mut bands);
        let mut out = Vec::new();
        for b in bands {
            let mut inner: Vec<usize> = (0..block).collect();
            shuffle(rng, &mut inner);
            out.extend(inner.iter().map(|i| b * block + i));
        }
        out
    };
    let rows = perm(rng, geo.bh, n / geo.bh);
    let cols = perm(rng, geo.bw, n / geo.bw);
    let tr = geo.bh == geo.bw && rnd(rng, 2) == 1;
    let mut x = vec![0u8; n * n];
    let mut y = vec![0u8; n * n];
    for r in 0..n {
        for c in 0..n {
            let src = rows[r] * n + cols[c];
            let dst = if tr { c * n + r } else { r * n + c };
            x[dst] = if p.x[src] == 0 { 0 } else { digit[p.x[src] as usize - 1] };
            y[dst] = digit[p.y[src] as usize - 1];
        }
    }
    Puzzle { x, y, diff: p.diff }
}

/// Rows `source,question,answer,rating` of the public Sudoku-Extreme CSV
/// (`.` = blank); every `stride`-th row, at most `max`.
pub fn sudoku_csv(path: &str, stride: usize, max: usize) -> Vec<Puzzle> {
    use std::io::{BufRead, BufReader};
    let f = BufReader::new(std::fs::File::open(path).expect("csv"));
    let mut out = Vec::new();
    for (i, line) in f.lines().skip(1).enumerate() {
        if i % stride != 0 {
            continue;
        }
        let line = line.unwrap();
        let parts: Vec<&str> = line.trim().split(',').collect();
        if parts.len() < 4 || parts[1].len() != 81 {
            continue;
        }
        let x: Vec<u8> = parts[1].bytes().map(|b| if b == b'.' { 0 } else { b - b'0' }).collect();
        let y: Vec<u8> = parts[2].bytes().map(|b| b - b'0').collect();
        out.push(Puzzle { x, y, diff: parts[3].parse().unwrap_or(0) });
        if out.len() >= max {
            break;
        }
    }
    out
}

// ─── mazes ─────────────────────────────────────────────────────────────────

/// `n×n` maze: a random spanning tree on the odd lattice plus `extra`
/// removed walls (loops), start and goal on free cells whose shortest path
/// is unique and at least `min_len` long. Input 0 wall, 1 free, 2 start,
/// 3 goal; target 1 on the path (ends included), else 0. `diff` = path length.
pub fn maze_gen(n: usize, rng: &mut Rng, extra: usize, min_len: usize) -> Puzzle {
    loop {
        let mut free = vec![false; n * n];
        let m = (n + 1) / 2; // lattice cells at even coordinates
        let cell = |i: usize, j: usize| 2 * i * n + 2 * j;
        let mut seen = vec![false; m * m];
        let mut stack = vec![(rnd(rng, m), rnd(rng, m))];
        seen[stack[0].0 * m + stack[0].1] = true;
        free[cell(stack[0].0, stack[0].1)] = true;
        while let Some(&(i, j)) = stack.last() {
            let mut nb = Vec::new();
            for (di, dj) in [(0i32, 1i32), (1, 0), (0, -1), (-1, 0)] {
                let (a, b) = (i as i32 + di, j as i32 + dj);
                if a >= 0 && b >= 0 && (a as usize) < m && (b as usize) < m && !seen[a as usize * m + b as usize] {
                    nb.push((a as usize, b as usize));
                }
            }
            if nb.is_empty() {
                stack.pop();
                continue;
            }
            let (a, b) = nb[rnd(rng, nb.len())];
            seen[a * m + b] = true;
            free[cell(a, b)] = true;
            free[(i + a) * n + (j + b)] = true; // the wall between them
            stack.push((a, b));
        }
        for _ in 0..extra {
            let (r, c) = (rnd(rng, n), rnd(rng, n));
            if (r + c) % 2 == 1 {
                free[r * n + c] = true;
            }
        }
        let cells: Vec<usize> = (0..n * n).filter(|&i| free[i]).collect();
        for _ in 0..20 {
            let (s, t) = (cells[rnd(rng, cells.len())], cells[rnd(rng, cells.len())]);
            if s == t {
                continue;
            }
            // BFS from s with shortest-path counts
            let mut dist = vec![u32::MAX; n * n];
            let mut ways = vec![0u64; n * n];
            let mut q = std::collections::VecDeque::new();
            dist[s] = 0;
            ways[s] = 1;
            q.push_back(s);
            let nbs = |i: usize| {
                let (r, c) = (i / n, i % n);
                let mut v = Vec::with_capacity(4);
                if r > 0 { v.push(i - n) }
                if r + 1 < n { v.push(i + n) }
                if c > 0 { v.push(i - 1) }
                if c + 1 < n { v.push(i + 1) }
                v
            };
            while let Some(i) = q.pop_front() {
                for j in nbs(i) {
                    if !free[j] {
                        continue;
                    }
                    if dist[j] == u32::MAX {
                        dist[j] = dist[i] + 1;
                        q.push_back(j);
                    }
                    if dist[j] == dist[i] + 1 {
                        ways[j] = (ways[j] + ways[i]).min(1 << 40);
                    }
                }
            }
            if ways[t] != 1 || (dist[t] as usize) < min_len {
                continue;
            }
            let mut x: Vec<u8> = free.iter().map(|&f| f as u8).collect();
            let mut y = vec![0u8; n * n];
            x[s] = 2;
            x[t] = 3;
            let mut at = t;
            y[at] = 1;
            while at != s {
                at = nbs(at).into_iter().find(|&j| free[j] && dist[j] + 1 == dist[at]).unwrap();
                y[at] = 1;
            }
            return Puzzle { x, y, diff: dist[t] };
        }
    }
}

/// One of the 8 symmetries of the square.
pub fn maze_aug(n: usize, rng: &mut Rng, p: &Puzzle) -> Puzzle {
    let k = rnd(rng, 8);
    let mut x = vec![0u8; n * n];
    let mut y = vec![0u8; n * n];
    for r in 0..n {
        for c in 0..n {
            let (mut a, mut b) = (r, c);
            if k & 1 == 1 { a = n - 1 - a }
            if k & 2 == 2 { b = n - 1 - b }
            if k & 4 == 4 { std::mem::swap(&mut a, &mut b) }
            x[a * n + b] = p.x[r * n + c];
            y[a * n + b] = p.y[r * n + c];
        }
    }
    Puzzle { x, y, diff: p.diff }
}
