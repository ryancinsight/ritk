//! Interchange contracts for loaded spatial volumes.

mod padding;
#[cfg(any(windows, target_arch = "wasm32", test))]
mod image_order;
mod structured;

#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use image_order::reorder_acquired_planes;
