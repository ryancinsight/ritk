//! Shared utilities for interpolation implementations.
//!
//! Provides zero-cost helpers consumed by both linear and nearest-neighbor
//! interpolation paths, eliminating duplicated clone-and-compare patterns.

pub mod in_bounds;

pub(crate) use in_bounds::zero_extent_output;
pub use in_bounds::{compute_oob_mask, in_zero_pad_window, OutOfBoundsMode};
