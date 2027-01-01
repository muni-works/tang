//! A loaded spin model that decodes several streams at once, callable from
//! any thread.
//!
//! The step programs live on one thread (a tang program is not `Send`);
//! [`SpinServer`] and its [`SpinStream`]s talk to it over channels and block
//! until the answer is there. The thread holds one decode program per lane
//! count (`1, 4, 16, …`) and a prefill program of several tokens per run, all
//! on one copy of the weights, and turns what is waiting into runs:
//!
//! - every open stream has a lane of the smallest decode program with room
//!   for all of them; when that changes, the streams' states move;
//! - a run steps every stream with a token waiting, so streams stepped from
//!   different threads share runs without knowing of each other;
//! - a prompt goes in whole chunks through the prefill program, one chunk
//!   between decode runs (the other streams keep stepping), and its last few
//!   tokens through the stream's lane;
//! - more streams than lanes: `open` waits until a stream is dropped.
//!
//! A stream that was just answered is expected back with its next token; a
//! run waits a moment for it ([`ServeOpts::gather`]), so streams that run at
//! the same pace keep sharing runs instead of taking turns.
use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tang_gpu::program::Runtime;

use crate::config::SpinConfig;
use crate::step::{Lanes, StepOpts, Weights};
use crate::weights::SpinWeights;

/// What a stream gets back for a token: the logits to sample from, or (a
/// greedy stream) the token the device picked.
#[derive(Clone, Debug, PartialEq)]
pub enum Next {
    /// `vocab` values.
    Logits(Vec<f32>),
    /// The id with the largest logit.
    Token(usize),
}

/// How a server is set up.
#[derive(Clone, Debug)]
pub struct ServeOpts {
    /// Lane counts of the decode programs, ascending; the last is the most
    /// streams decoded together.
    pub lanes: Vec<usize>,
    /// Tokens per run of the prefill program (1 or less: none, a prompt goes
    /// in one token per run).
    pub chunk: usize,
    /// How long after a run's answers went out the next run waits for the
    /// streams it answered to come back with a token.
    pub gather: Duration,
    pub step: StepOpts,
}

/// What a server has done so far.
#[derive(Clone, Copy, Debug, Default)]
pub struct ServeStats {
    /// Runs of the decode programs.
    pub runs: usize,
    /// Tokens those runs took, over all lanes (prompt tails included).
    pub tokens: usize,
    /// Runs of the prefill program.
    pub chunks: usize,
    /// Seconds in runs and their read-back.
    pub busy: f64,
    /// Seconds spent waiting for answered streams to come back.
    pub gathering: f64,
}

impl ServeOpts {
    /// Up to `max` streams at once: decode programs of 1, 4, 16, … lanes and
    /// one of `max`, prompts in chunks of 32.
    pub fn lanes(max: usize) -> Self {
        let max = max.max(1);
        let mut lanes: Vec<usize> = std::iter::successors(Some(1usize), |b| b.checked_mul(4)).take_while(|&b| b < max).collect();
        lanes.push(max);
        Self { lanes, chunk: 32, gather: Duration::from_micros(1000), step: StepOpts::default() }
    }
}

enum Msg {
    Open { tokens: Vec<usize>, greedy: bool, reply: Sender<Result<(u64, Next), String>> },
    Step { id: u64, tok: usize, reply: Sender<Result<Next, String>> },
    Close { id: u64 },
    Stats { reply: Sender<ServeStats> },
}

/// The model, loaded. Dropping it and all its streams ends its thread and
/// frees the device memory.
pub struct SpinServer {
    tx: Sender<Msg>,
    cfg: SpinConfig,
    lanes: usize,
}

/// An open stream. Dropping it frees its lane.
pub struct SpinStream {
    tx: Sender<Msg>,
    id: u64,
    vocab: usize,
}

impl SpinServer {
    /// Build the programs on a thread of their own and upload the weights.
    /// An error when there is no CUDA device or the programs cannot be built.
    pub fn start(cfg: SpinConfig, weights: SpinWeights, opts: ServeOpts) -> Result<Arc<Self>, String> {
        cfg.check()?;
        let mut tiers = opts.lanes.clone();
        tiers.sort_unstable();
        tiers.dedup();
        if tiers.first().is_none_or(|&b| b == 0) {
            return Err("lane counts must be positive".into());
        }
        let lanes = *tiers.last().unwrap();
        let (tx, rx) = channel();
        let (ready_tx, ready_rx) = channel();
        let thread_cfg = cfg.clone();
        let opts = ServeOpts { lanes: tiers, ..opts };
        std::thread::Builder::new()
            .name("spin-gpu".into())
            .spawn(move || {
                let Some(rt) = Runtime::cuda_capturable() else {
                    let _ = ready_tx.send(Err("no CUDA device".to_string()));
                    return;
                };
                let first = Lanes::new(&rt, &thread_cfg, Weights::Host(&weights), opts.lanes[0], 1, opts.step);
                drop(weights);
                let from = Weights::Of(&first);
                let rest: Vec<Lanes> =
                    opts.lanes[1..].iter().map(|&b| Lanes::new(&rt, &thread_cfg, from, b, 1, opts.step)).collect();
                let pre = (opts.chunk > 1).then(|| Lanes::new(&rt, &thread_cfg, from, 1, opts.chunk, opts.step));
                let mut tiers = vec![first];
                tiers.extend(rest);
                let _ = ready_tx.send(Ok(()));
                Sched {
                    rt,
                    tiers,
                    pre,
                    cur: 0,
                    streams: Vec::new(),
                    waiting: VecDeque::new(),
                    filling: None,
                    next_id: 0,
                    gather: opts.gather,
                    answered: Instant::now(),
                    stats: ServeStats::default(),
                }
                .serve(rx);
            })
            .map_err(|e| format!("spin-gpu thread: {e}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Arc::new(Self { tx, cfg, lanes })),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("the step programs could not be built (the spin-gpu thread panicked)".into()),
        }
    }

    /// Token ids are `0..vocab`; a `Next::Logits` row has this length.
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    /// Most streams decoded together (further ones wait in `open`).
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Positions per training window of the checkpoint. A stream is not
    /// limited to it: its state does not grow with the text.
    pub fn seq(&self) -> usize {
        self.cfg.ctx
    }

    pub fn config(&self) -> &SpinConfig {
        &self.cfg
    }

    /// Runs and tokens so far.
    pub fn stats(&self) -> Result<ServeStats, String> {
        let (reply, answer) = channel();
        self.tx.send(Msg::Stats { reply }).map_err(|_| gone())?;
        answer.recv().map_err(|_| gone())
    }

    /// Prefill `tokens` (non-empty) and return the stream plus what follows
    /// the last one. A `greedy` stream is answered with `Next::Token`.
    pub fn open(&self, tokens: Vec<usize>, greedy: bool) -> Result<(SpinStream, Next), String> {
        if tokens.is_empty() {
            return Err("open: no tokens".into());
        }
        if let Some(bad) = tokens.iter().find(|&&t| t >= self.cfg.vocab) {
            return Err(format!("open: token {bad} of a vocabulary of {}", self.cfg.vocab));
        }
        let (reply, answer) = channel();
        self.tx.send(Msg::Open { tokens, greedy, reply }).map_err(|_| gone())?;
        let (id, next) = answer.recv().map_err(|_| gone())??;
        Ok((SpinStream { tx: self.tx.clone(), id, vocab: self.cfg.vocab }, next))
    }
}

impl SpinStream {
    /// Feed `tok`, get what follows it.
    pub fn step(&self, tok: usize) -> Result<Next, String> {
        if tok >= self.vocab {
            return Err(format!("step: token {tok} of a vocabulary of {}", self.vocab));
        }
        let (reply, answer) = channel();
        self.tx.send(Msg::Step { id: self.id, tok, reply }).map_err(|_| gone())?;
        answer.recv().map_err(|_| gone())?
    }
}

impl Drop for SpinStream {
    fn drop(&mut self) {
        let _ = self.tx.send(Msg::Close { id: self.id });
    }
}

fn gone() -> String {
    "the spin-gpu thread is gone".to_string()
}

/// A stream on the GPU thread.
struct Stream {
    id: u64,
    /// Its lane of the current decode program.
    lane: usize,
    greedy: bool,
    /// Prompt tokens not fed yet.
    prompt: VecDeque<usize>,
    /// The token of a `step` waiting for its run.
    want: Option<usize>,
    /// Who waits for this stream's next answer.
    opener: Option<Sender<Result<(u64, Next), String>>>,
    stepper: Option<Sender<Result<Next, String>>>,
    /// Answered by the last run and not heard from since.
    due: bool,
}

struct Sched {
    rt: Runtime,
    /// Decode programs, ascending lane count.
    tiers: Vec<Lanes>,
    pre: Option<Lanes>,
    /// The decode program that holds the streams' states.
    cur: usize,
    streams: Vec<Stream>,
    /// Opens with no lane yet.
    waiting: VecDeque<Msg>,
    /// The stream whose prompt the prefill program holds.
    filling: Option<u64>,
    next_id: u64,
    gather: Duration,
    /// When the last run's answers went out.
    answered: Instant,
    stats: ServeStats,
}

impl Sched {
    fn serve(mut self, rx: Receiver<Msg>) {
        loop {
            // everything that arrived; with nothing to run, wait for more
            let mut idle = !self.busy();
            loop {
                let msg = if idle {
                    match rx.recv() {
                        Ok(m) => m,
                        Err(_) => return,
                    }
                } else {
                    match rx.try_recv() {
                        Ok(m) => m,
                        Err(_) => break,
                    }
                };
                idle = false;
                self.take(msg);
            }
            // streams answered by the last run are on their way back: give them a moment
            let t0 = Instant::now();
            while self.streams.iter().any(|s| s.due) && self.streams.iter().any(|s| s.want.is_some()) {
                let Some(left) = (self.answered + self.gather).checked_duration_since(Instant::now()) else { break };
                match rx.recv_timeout(left) {
                    Ok(msg) => self.take(msg),
                    Err(_) => break,
                }
            }
            self.stats.gathering += t0.elapsed().as_secs_f64();
            for s in &mut self.streams {
                s.due = false;
            }
            self.admit();
            self.fill();
            self.decode();
        }
    }

    /// A run is due: a prompt to feed or a step to take.
    fn busy(&self) -> bool {
        self.streams.iter().any(|s| s.want.is_some() || !s.prompt.is_empty())
    }

    fn take(&mut self, msg: Msg) {
        match msg {
            Msg::Open { .. } => self.waiting.push_back(msg),
            Msg::Step { id, tok, reply } => match self.streams.iter_mut().find(|s| s.id == id) {
                Some(s) => (s.want, s.stepper, s.due) = (Some(tok), Some(reply), false),
                None => drop(reply.send(Err("step: no such stream".into()))),
            },
            Msg::Close { id } => {
                self.streams.retain(|s| s.id != id);
                if self.filling == Some(id) {
                    self.filling = None;
                }
                self.settle();
            }
            Msg::Stats { reply } => drop(reply.send(self.stats)),
        }
    }

    /// Opens that fit take a lane.
    fn admit(&mut self) {
        let max = self.tiers.last().unwrap().b;
        while self.streams.len() < max {
            let Some(Msg::Open { tokens, greedy, reply }) = self.waiting.pop_front() else { break };
            let id = self.next_id;
            self.next_id += 1;
            // a lane of the current program for now; `settle` moves everyone if it is too small
            let lane = (0..).find(|l| self.streams.iter().all(|s| s.lane != *l)).unwrap();
            self.streams.push(Stream {
                id,
                lane,
                greedy,
                prompt: tokens.into(),
                want: None,
                opener: Some(reply),
                stepper: None,
                due: false,
            });
            self.settle();
            let lane = self.streams.last().unwrap().lane;
            self.tiers[self.cur].reset(&self.rt, lane);
        }
    }

    /// The streams' states sit in the smallest decode program with a lane
    /// for each: move them when that is another one.
    fn settle(&mut self) {
        let count = self.streams.len();
        let to = self.tiers.iter().position(|t| t.b >= count).unwrap();
        if to == self.cur {
            return;
        }
        for (lane, s) in self.streams.iter_mut().enumerate() {
            // a stream just admitted has no state yet (its lane may not exist in the old program)
            if s.lane < self.tiers[self.cur].b {
                self.tiers[to].take(&self.rt, lane, &self.tiers[self.cur], s.lane);
            }
            s.lane = lane;
        }
        self.cur = to;
    }

    /// One chunk of one prompt through the prefill program.
    fn fill(&mut self) {
        let Some(pre) = self.pre.as_mut() else { return };
        let chunk = pre.t;
        if self.filling.is_none() {
            // a prompt still whole (nothing of it fed) with a chunk or more to go
            let fresh = self.streams.iter().find(|s| s.opener.is_some() && s.want.is_none() && s.prompt.len() >= chunk);
            let Some(s) = fresh else { return };
            // only a prompt not started in its lane: its state is still the empty one
            self.filling = Some(s.id);
            pre.reset(&self.rt, 0);
        }
        let id = self.filling.unwrap();
        let s = self.streams.iter_mut().find(|s| s.id == id).unwrap();
        let ids: Vec<usize> = s.prompt.drain(..chunk).collect();
        let t0 = Instant::now();
        pre.advance(&self.rt, &[Some(&ids)]);
        self.stats.chunks += 1;
        if s.prompt.len() >= chunk {
            return;
        }
        // the chunks are in: the state moves to the stream's lane
        self.filling = None;
        self.tiers[self.cur].take(&self.rt, s.lane, pre, 0);
        if s.prompt.is_empty() {
            let next = if s.greedy {
                Next::Token(pre.best(&self.rt)[0])
            } else {
                let mut logits = pre.logits(&self.rt);
                logits.truncate(pre.vocab);
                Next::Logits(logits)
            };
            let _ = s.opener.take().unwrap().send(Ok((s.id, next)));
            (s.due, self.answered) = (true, Instant::now());
        }
        self.stats.busy += t0.elapsed().as_secs_f64();
    }

    /// One run of the decode program: every stream with a step waiting or
    /// prompt tokens left (and not in the prefill program) takes one token.
    fn decode(&mut self) {
        let prog = &mut self.tiers[self.cur];
        let chunk = self.pre.as_ref().map_or(usize::MAX, |p| p.t);
        let mut fed: Vec<[usize; 1]> = vec![[0]; prog.b];
        let mut active = vec![false; prog.b];
        for s in &mut self.streams {
            // a prompt with whole chunks to go waits for the prefill program
            let chunks_left = s.opener.is_some() && s.want.is_none() && s.prompt.len() >= chunk;
            if Some(s.id) == self.filling || chunks_left {
                continue;
            }
            let tok = match s.prompt.pop_front() {
                Some(tok) => Some(tok),
                None => s.want.take(),
            };
            if let Some(tok) = tok {
                fed[s.lane] = [tok];
                active[s.lane] = true;
            }
        }
        if !active.iter().any(|&a| a) {
            return;
        }
        let work: Vec<Option<&[usize]>> = (0..prog.b).map(|l| active[l].then(|| fed[l].as_slice())).collect();
        let t0 = Instant::now();
        prog.advance(&self.rt, &work);
        self.stats.runs += 1;
        self.stats.tokens += active.iter().filter(|&&a| a).count();
        // answers: streams whose prompt is in, and streams that stepped
        let due = |s: &Stream| active[s.lane] && s.prompt.is_empty();
        let logits = self.streams.iter().any(|s| due(s) && !s.greedy).then(|| prog.logits(&self.rt));
        let best = self.streams.iter().any(|s| due(s) && s.greedy).then(|| prog.best(&self.rt));
        let vocab = prog.vocab;
        self.stats.busy += t0.elapsed().as_secs_f64();
        for s in self.streams.iter_mut().filter(|s| due(s)) {
            s.due = true;
            let next = match (&best, &logits) {
                (Some(best), _) if s.greedy => Next::Token(best[s.lane]),
                (_, Some(logits)) => Next::Logits(logits[s.lane * vocab..(s.lane + 1) * vocab].to_vec()),
                _ => unreachable!(),
            };
            if let Some(opener) = s.opener.take() {
                let _ = opener.send(Ok((s.id, next)));
            } else if let Some(stepper) = s.stepper.take() {
                let _ = stepper.send(Ok(next));
            }
        }
        self.answered = Instant::now();
    }
}

// a server is shared by request threads, a stream is handed to one
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    fn handed<T: Send>() {}
    shared::<SpinServer>();
    handed::<SpinStream>();
};
