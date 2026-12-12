// The crate's last `unsafe` (unchecked B-spline coefficient reads) was
// replaced by checked indexing in #1463; keep it that way.
#![forbid(unsafe_code)]

pub mod interpolation;
pub mod native;
pub use interpolation::*;
