//! Consolidated interpolation test module (Sprint 353).
//!
//! Each kernel's tests live in its own sub-module file under `tests/`,
//! included from here so `cargo test -p ritk-core --lib interpolation::tests`
//! runs them all as a single suite.

mod gaussian;
mod linear;
mod sinc;
mod sinc_windows;
mod zero_extent;
mod zero_pad_window;
