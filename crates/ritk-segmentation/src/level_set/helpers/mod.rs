//! Single source of truth (SSOT) for level-set numerical primitives.

pub mod edges;
pub mod evolve;
pub mod front;
pub mod grid;
pub mod indexing;
pub mod math;
pub mod ops;

pub(crate) use edges::{edge_stopping_fields, smooth_or_borrow, widen};
pub(crate) use front::{
    binary_mask, checked_grid, edge_driven, evolve_slices_with_metric, speed_driven, MaxAbsRate,
    RootMeanSquare, Schedule, Weights,
};
pub(crate) use grid::{compute_curvature_into, map_stencils, Grid};
pub(crate) use math::{regularised_dirac, regularised_heaviside};

#[cfg(test)]
#[path = "../tests_helpers.rs"]
mod tests;
