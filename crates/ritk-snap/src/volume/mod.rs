//! Interchange contracts for loaded spatial volumes.

mod image_order;
mod padding;
mod structured;

pub(crate) use image_order::plan_image_browse;
pub(crate) use image_order::{browse_index, physical_plane};
