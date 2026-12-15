//! Python-exposed deformable image registration algorithms.
//!
//! All registration functions delegate to `ritk-registration` crate
//! implementations.  This module handles PyO3 boundary conversion
//! (PyImage ↔ flat `Vec<f32>`) and result packing only.
//!
//! # Submodules
//! - `demons`: Thirion, Diffeomorphic, and Symmetric Demons.
//! - `multires`: Multi-resolution and Inverse-consistent Demons.
//! - `syn`:     Greedy SyN, BSpline FFD, Multi-resolution SyN, BSpline SyN, LDDMM.
//! - `atlas`:   Population atlas building, majority vote fusion, Joint Label Fusion.
//! - `parcellation`: Atlas-driven subject parcellation — registration, label
//!   warping, and fusion in one call.

mod atlas;
mod demons;
mod global_mi;
mod multires;
mod parcellation;
mod syn;

pub use atlas::*;
pub use demons::*;
pub use global_mi::*;
pub use multires::*;
pub use parcellation::*;
pub use syn::*;

use pyo3::prelude::*;

use crate::errors::{RitkPyError, RitkResult};
use crate::image::ScalarImage;

/// ITK's default coordinate tolerance, as a fraction of the reference spacing.
const GRID_COORDINATE_TOLERANCE: f64 = 1e-6;
/// ITK's default direction-cosine tolerance.
const GRID_DIRECTION_TOLERANCE: f64 = 1e-6;

/// Require `other` to occupy the same physical grid as `reference`.
///
/// The deformable engines pair voxel `i` of each input by index, so equal
/// shapes are not enough: a different origin, spacing or direction would
/// start the registration from the wrong correspondence (SimpleITK and ANTs
/// start from the physical identity instead). Callers check shapes first.
pub(crate) fn ensure_same_grid(
    what: &str,
    reference: &ScalarImage,
    other: &ScalarImage,
) -> RitkResult<()> {
    let reference_spacing = reference.spacing().to_array();
    let other_spacing = other.spacing().to_array();
    let tolerance = GRID_COORDINATE_TOLERANCE
        * reference_spacing
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
    let close = |a: &[f64], b: &[f64], tolerance: f64| {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
    };
    let reference_direction: Vec<f64> = reference.direction().iter().copied().collect();
    let other_direction: Vec<f64> = other.direction().iter().copied().collect();
    if reference.coordinate_map() == other.coordinate_map()
        && close(&reference_spacing, &other_spacing, tolerance)
        && close(
            reference.origin().as_slice(),
            other.origin().as_slice(),
            tolerance,
        )
        && close(
            &reference_direction,
            &other_direction,
            GRID_DIRECTION_TOLERANCE,
        )
    {
        return Ok(());
    }
    Err(RitkPyError::runtime(format!(
        "{what} has the same shape but a different grid (origin {:?} vs {:?}, spacing {:?} \
         vs {:?}, direction or coordinate map); registration pairs voxels by index, so resample it onto the \
         reference grid first",
        other.origin().as_slice(),
        reference.origin().as_slice(),
        other_spacing,
        reference_spacing
    )))
}

/// Register the `registration` submodule and all exposed functions.
pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "registration")?;
    m.add_function(wrap_pyfunction!(demons_register, &m)?)?;
    m.add_function(wrap_pyfunction!(diffeomorphic_demons_register, &m)?)?;
    m.add_function(wrap_pyfunction!(level_set_motion_register, &m)?)?;
    m.add_function(wrap_pyfunction!(symmetric_demons_register, &m)?)?;
    m.add_function(wrap_pyfunction!(inverse_consistent_demons_register, &m)?)?;
    m.add_class::<PyMultiresDemonsOptions>()?;
    m.add_function(wrap_pyfunction!(multires_demons_register, &m)?)?;
    m.add_class::<PySynConfig>()?;
    m.add_function(wrap_pyfunction!(syn_register, &m)?)?;
    m.add_class::<PyBSplineFfdConfig>()?;
    m.add_function(wrap_pyfunction!(bspline_ffd_register, &m)?)?;
    m.add_class::<PyMultiresSynOptions>()?;
    m.add_function(wrap_pyfunction!(multires_syn_register, &m)?)?;
    m.add_class::<PyBSplineSynOptions>()?;
    m.add_function(wrap_pyfunction!(bspline_syn_register, &m)?)?;
    m.add_class::<PyLddmmConfig>()?;
    m.add_function(wrap_pyfunction!(lddmm_register, &m)?)?;
    m.add_class::<PyAtlasBuildOptions>()?;
    m.add_function(wrap_pyfunction!(build_atlas, &m)?)?;
    m.add_function(wrap_pyfunction!(majority_vote_fusion, &m)?)?;
    m.add_function(wrap_pyfunction!(joint_label_fusion_py, &m)?)?;
    m.add_class::<PyAtlasParcellationResult>()?;
    m.add_function(wrap_pyfunction!(parcellate_with_atlases, &m)?)?;
    m.add_class::<PyGlobalMiOptions>()?;
    m.add_function(wrap_pyfunction!(global_mi_register, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}

#[cfg(test)]
mod tests;
