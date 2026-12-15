//! Lossless, typed front ends.
//!
//! The rest of the crate is error-bounded float coding. This module codes
//! data exactly, where knowing its structure beats a generic byte coder:
//!
//! - [`arans`] — adaptive multi-symbol rANS (no transmitted tables);
//! - [`intcol`] — `u64` columns with delta / sorted-delta transforms, in
//!   seekable blocks;
//! - [`graph`] — link-graph adjacency with in-degree ranking.
//!
//! Strings are not modelled here yet; callers hand them to zstd.

pub mod arans;
pub mod graph;
pub mod intcol;
