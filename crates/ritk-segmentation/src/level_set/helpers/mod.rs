//! Single source of truth (SSOT) for level-set numerical primitives.

pub mod edges;
pub mod evolve;
pub mod front;
pub mod grid;
pub mod indexing;
pub mod math;
pub mod ops;

pub(crate) use edges::{edge_stopping_fields, widen};
pub(crate) use evolve::{checked_dims, evolve_to_convergence};
pub(crate) use front::{
    binary_mask, checked_grid, edge_driven, MaxAbsRate, RootMeanSquare, Schedule, Weights,
};
pub(crate) use grid::Grid;
pub(crate) use indexing::idx_clamped;
pub(crate) use math::{regularised_dirac, regularised_heaviside, smooth_or_borrow};
pub(crate) use ops::{compute_curvature_into, evolve_slices_with_metric};

#[cfg(test)]
#[path = "../tests_helpers.rs"]
mod tests;
