//! spectral2: a gradient-free sequence core with STATE-DEPENDENT turns.
//! Two-stage regression (Hefny, Downey & Gordon 2015) for a predictive-state filter whose update is
//! bilinear in random Fourier features of the state and the input symbol (RFF-PSR / PSRNN style,
//! Downey et al. 2017, without their backprop): q' = W_x^T [1, q, RFF(q)], W_x by ridge in closed form,
//! online by RLS (rank-1 Woodbury). CPU, tang-la.
//!   spectral2 dfa [task]   state-tracking sanity checks (oracle stage 1)
//!   spectral2 text ...     enwik8 (see text.rs for env vars)
mod dfa;
mod filter;
mod la;
mod text;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = std::env::var("S2_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    match args.get(0).map(|s| s.as_str()) {
        Some("dfa") => dfa::run(&args[1..]),
        Some("text") => text::run(&args[1..]),
        _ => eprintln!("usage: spectral2 dfa|text"),
    }
}
