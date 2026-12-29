use crate::errors::{RitkPyError, RitkResult};
use crate::image::{into_py_image, PyImage};
use coeus_core::MoiraiBackend;
use pyo3::prelude::*;
use ritk_filter::{
    BinaryPruningFilter, BinaryThinningFilter, ErodeObjectMorphologyFilter, HitOrMissTransform,
    HoleFillCandidates, VotingBinaryHoleFillingImageFilter, VotingBinaryImageFilter,
};
use std::sync::Arc;

/// Thin a binary image to its 1-pixel-wide skeleton, matching
/// `SimpleITK.BinaryThinning` (2-D Gonzalez & Woods thinning).
///
/// Input is binarized (`≠ 0 → 1`) and iteratively thinned per `z`-plane until
/// stable. Output is binary (`1.0` skeleton, `0.0` background). 2-D filter:
/// apply to a `z = 1` image (each plane is thinned independently otherwise).
///
/// Args:
///     image: Input binary PyImage.
///
/// Returns:
///     Skeleton PyImage, same shape and spatial metadata as input.
#[pyfunction]
pub fn binary_thinning(py: Python<'_>, image: &PyImage) -> RitkResult<PyImage> {
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        BinaryThinningFilter::new()
            .apply_native(native.as_ref(), &backend)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

/// Prune short spurs from a binary skeleton, matching `SimpleITK.BinaryPruning`
/// (2-D). Each of `iteration` raster-order in-place sweeps removes foreground
/// pixels with fewer than two 8-neighbours (endpoints / isolated pixels). Output
/// is binary; apply to a `z = 1` image. ITK default `iteration = 3`.
///
/// Args:
///     image:     Input binary PyImage.
///     iteration: Number of pruning sweeps (default 3).
///
/// Returns:
///     Pruned PyImage, same shape and spatial metadata as input.
#[pyfunction]
#[pyo3(signature = (image, iteration=3))]
pub fn binary_pruning(py: Python<'_>, image: &PyImage, iteration: usize) -> RitkResult<PyImage> {
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        BinaryPruningFilter::new(iteration)
            .apply_native(native.as_ref(), &backend)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

/// Erode an object's surface with a box structuring element, matching
/// `SimpleITK.ErodeObjectMorphology` (box kernel).
///
/// Object voxels (== `object_value`) on the object boundary — having any 3×3×3
/// neighbour that is not the object value, with out-of-image neighbours treated
/// as non-object — paint their `(2r+1)³` box footprint with `background_value`.
/// Unlike grayscale erosion, this erodes objects that touch the image border.
///
/// Args:
///     image:            Input PyImage.
///     radius:           Box structuring-element radius per axis (default 1).
///     object_value:     Pixel value identifying the object (default 1.0).
///     background_value: Value written to eroded voxels (default 0.0).
///
/// Returns:
///     Eroded PyImage with identical shape and spatial metadata.
#[pyfunction]
#[pyo3(signature = (image, radius=1, object_value=1.0_f32, background_value=0.0_f32))]
pub fn erode_object_morphology(
    py: Python<'_>,
    image: &PyImage,
    radius: usize,
    object_value: f32,
    background_value: f32,
) -> RitkResult<PyImage> {
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        ErodeObjectMorphologyFilter::new([radius, radius, radius], object_value, background_value)
            .apply_native(native.as_ref(), &backend)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

/// Apply hit-or-miss transform for shape detection in binary images.
///
/// Args:
///     image:     Binary input PyImage.
///     fg_radius: Foreground structuring element radius.
///     bg_radius: Background structuring element radius.
#[pyfunction]
#[pyo3(signature = (image, fg_radius=1_usize, bg_radius=2_usize))]
pub fn hit_or_miss(
    py: Python<'_>,
    image: &PyImage,
    fg_radius: usize,
    bg_radius: usize,
) -> RitkResult<PyImage> {
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        HitOrMissTransform::new(fg_radius, bg_radius)
            .apply_native(native.as_ref(), &backend)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

/// One voting (cellular-automaton) step on a binary image: a background voxel
/// becomes foreground if ≥ `birth_threshold` of its `(2·radius+1)³` neighbours
/// are foreground; a foreground voxel survives if ≥ `survival_threshold` are.
/// ITK Parity: VotingBinaryImageFilter (`sitk.VotingBinary`).
#[pyfunction]
#[pyo3(signature = (image, radius = 1, birth_threshold = 1, survival_threshold = 1, foreground_value = 1.0, background_value = 0.0))]
pub fn voting_binary(
    py: Python<'_>,
    image: &PyImage,
    radius: usize,
    birth_threshold: usize,
    survival_threshold: usize,
    foreground_value: f32,
    background_value: f32,
) -> RitkResult<PyImage> {
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        VotingBinaryImageFilter::new(
            radius,
            birth_threshold,
            survival_threshold,
            foreground_value,
            background_value,
        )
        .apply_native(native.as_ref(), &backend)
        .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

/// `candidates` keyword of the voting hole-filling bindings (#1651):
/// `"background"` (ITK, default) or `"non_foreground"` (ritk before #1651).
/// The bindings take an `f32` foreground value, so `Foreground::Exactly`, for
/// which the core's `ByPredicate` default is the ITK rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyHoleFillCandidates {
    /// Only voxels equal to `background_value` can be filled.
    Background,
    /// Any non-foreground voxel can be filled; unfilled ones become background.
    NonForeground,
}

impl<'a, 'py> FromPyObject<'a, 'py> for PyHoleFillCandidates {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let s: String = ob.extract()?;
        match s.to_lowercase().as_str() {
            "background" => Ok(Self::Background),
            "non_foreground" => Ok(Self::NonForeground),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "candidates: expected 'background' or 'non_foreground', got '{other}'"
            ))),
        }
    }
}

impl From<PyHoleFillCandidates> for HoleFillCandidates {
    fn from(val: PyHoleFillCandidates) -> Self {
        match val {
            PyHoleFillCandidates::Background => Self::BackgroundValue,
            PyHoleFillCandidates::NonForeground => Self::NonForeground,
        }
    }
}

/// Fill background holes by majority vote: a voxel equal to `background_value`
/// becomes foreground when ≥ `(W−1)/2 + majority_threshold` of its
/// `(2·radius+1)³` neighbours (clamp boundary, `W` = full window) are
/// foreground; every other voxel is written as `foreground_value`. ITK Parity:
/// VotingBinaryHoleFillingImageFilter (`sitk.VotingBinaryHoleFilling`).
/// `candidates="non_foreground"` fills any non-foreground voxel and writes
/// background where it does not fill (ritk before #1651).
#[pyfunction]
#[pyo3(signature = (image, radius = 1, majority_threshold = 1, foreground_value = 1.0, background_value = 0.0, candidates = PyHoleFillCandidates::Background))]
pub fn voting_binary_hole_filling(
    py: Python<'_>,
    image: &PyImage,
    radius: usize,
    majority_threshold: usize,
    foreground_value: f32,
    background_value: f32,
    candidates: PyHoleFillCandidates,
) -> RitkResult<PyImage> {
    let filter = VotingBinaryHoleFillingImageFilter::new(
        [radius, radius, radius],
        majority_threshold,
        foreground_value,
        background_value,
    )
    .with_candidates(candidates.into());
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        filter
            .apply_native(native.as_ref(), &backend)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}

/// Iteratively fill background holes by majority vote, repeating the
/// hole-filling pass up to `max_iterations` times (stopping after a pass that
/// fills nothing). ITK Parity: VotingBinaryIterativeHoleFillingImageFilter
/// (`sitk.VotingBinaryIterativeHoleFilling`). `candidates` as for
/// `voting_binary_hole_filling`.
#[pyfunction]
#[pyo3(signature = (image, radius = 1, max_iterations = 10, majority_threshold = 1, foreground_value = 1.0, background_value = 0.0, candidates = PyHoleFillCandidates::Background))]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors sitk.VotingBinaryIterativeHoleFilling"
)]
pub fn voting_binary_iterative_hole_filling(
    py: Python<'_>,
    image: &PyImage,
    radius: usize,
    max_iterations: usize,
    majority_threshold: usize,
    foreground_value: f32,
    background_value: f32,
    candidates: PyHoleFillCandidates,
) -> RitkResult<PyImage> {
    let filter = VotingBinaryHoleFillingImageFilter::new(
        [radius, radius, radius],
        majority_threshold,
        foreground_value,
        background_value,
    )
    .with_candidates(candidates.into());
    let native = Arc::clone(&image.inner);
    let backend = MoiraiBackend;
    py.detach(|| {
        filter
            .apply_iterative_native(native.as_ref(), max_iterations, &backend)
            .map_err(|e| RitkPyError::runtime(e.to_string()))
    })
    .map(into_py_image)
}
