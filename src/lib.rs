//! # lau-information-theory
//!
//! Shannon information theory: entropy, mutual information, channel capacity,
//! source coding, and agent communication analysis.

#![allow(clippy::needless_range_loop)] // matrix code indexes by row and column

pub mod agent;
pub mod channel;
pub mod coding;
pub mod divergence;
pub mod entropy;
pub mod inequalities;
pub mod kraft;
pub mod mutual_info;
pub mod rate_distortion;

pub use agent::*;
pub use channel::*;
pub use coding::*;
pub use divergence::*;
pub use entropy::*;
pub use inequalities::*;
pub use kraft::*;
pub use mutual_info::*;
pub use rate_distortion::*;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
