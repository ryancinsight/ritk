//! Interchange contracts for loaded spatial volumes.

#[cfg(any(windows, target_arch = "wasm32", test))]
mod image_order;
mod padding;
mod structured;

#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use image_order::reorder_acquired_planes;
