//! Interchange contracts for loaded spatial volumes.

mod image_order;
mod padding;
mod structured;

#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use image_order::plan_image_browse;
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) use image_order::{browse_index, physical_plane};
