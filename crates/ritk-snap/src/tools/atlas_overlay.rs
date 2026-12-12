//! Atlas-overlay registration tool.
//!
//! Builds the fixed-to-moving index map from both volumes' physical geometry.
//! The existing 9-DOF affine MI optimizer refines this map on a shared,
//! block-averaged primary grid. The final pull resample applies the composed
//! transform directly to the original secondary samples.

use anyhow::{ensure, Context, Result};
use eunomia::FloatElement;
use gaia_cartesian::nearest_sample_index;
use leto::Array3;
use ritk_registration::classical::engine::config::ClassicalConfig;
use ritk_registration::classical::spatial::transform_point;
use ritk_registration::classical::{
    HistogramEstimator, ImageRegistration, IntensityRange, MutualInformationMetric,
    NmiNormalization,
};
use ritk_registration::AffineTransform;
use std::sync::Arc;

use super::super::LoadedVolume;

#[path = "atlas_overlay_geometry.rs"]
mod geometry;
use geometry::{compose_refinement, physical_initialization, SHRINK};

const MI_TOLERANCE: f64 = 1e-9;

/// Outcome of registering the compare volume onto the primary grid.
#[derive(Debug)]
pub struct AtlasOverlayOutcome {
    /// Full-resolution voxel-space transform mapping fixed voxels to moving
    /// voxels (`out[x] = moving[T(x)]`, the registration engine convention).
    pub transform: [f64; 16],
    /// Coarse-grid normalized mutual information for physical initialization.
    pub mi_before: f64,
    /// Coarse-grid normalized mutual information for the accepted transform.
    /// Both scores use the same fully sampled blocks.
    pub mi_after: f64,
    /// Hill-climbing iterations executed.
    pub iterations: usize,
    /// Moving volume resampled onto the primary grid and geometry, fused-ready.
    pub resampled: LoadedVolume,
}

/// Register `secondary` onto the `primary` grid.
///
/// Only coarse blocks with eight in-field samples count toward acceptance.
/// The initial and accepted maps must share at least eight blocks and one
/// quarter of the primary coarse grid, rounded up, with positive normalized
/// mutual information for the accepted map. A refinement must improve the
/// score on this common support. An informative physical initialization can
/// itself be accepted. The result adopts the primary grid and its optional
/// frame-of-reference UID and still requires visual alignment review.
///
/// # Errors
/// Returns an error for an invalid input volume, a zero iteration budget,
/// insufficient overlap or image information, or a registration engine error.
pub fn register_secondary_to_primary(
    primary: &LoadedVolume,
    secondary: &LoadedVolume,
    max_iterations: usize,
) -> Result<AtlasOverlayOutcome> {
    ensure!(max_iterations > 0, "iteration budget must be positive");
    ensure!(primary.channels == 1, "primary must be single-channel");
    ensure!(secondary.channels == 1, "secondary must be single-channel");
    let fixed_count = validate_volume(primary).context("invalid primary volume")?;
    validate_volume(secondary).context("invalid secondary volume")?;

    let initial = physical_initialization(primary, secondary).context("image geometry")?;
    let coarse_shape = primary.shape.map(|extent| extent / SHRINK);
    let fixed_coarse = Array3::from_shape_vec(
        coarse_shape,
        block_means(coarse_shape, |index| {
            Some(f64::from(primary.data[flat_offset(index, primary.shape)]))
        }),
    )
    .map_err(|error| anyhow::anyhow!("fixed coarse grid: {error}"))?;
    let fixed = fixed_coarse
        .as_slice()
        .context("fixed coarse grid storage")?;
    let baseline = projected_block_means(secondary, coarse_shape, &initial);
    let mut common: Vec<_> = baseline.iter().map(|value| value.is_finite()).collect();
    let minimum_support = fixed.len().div_ceil(4).max(8);
    ensure!(
        has_support(&common, minimum_support),
        "insufficient physical overlap for atlas registration"
    );

    let fixed_range = intensity_range(fixed, &common).context("primary overlap intensity")?;
    let moving_range =
        intensity_range(&baseline, &common).context("secondary overlap intensity")?;
    let metric = mi_metric(fixed_range, moving_range)?;
    let baseline_mi = normalized_mi(&metric, fixed, &baseline, &common)?;

    let moving_coarse = Array3::from_shape_vec(
        coarse_shape,
        baseline
            .iter()
            .map(|&value| if value.is_finite() { value } else { 0.0 })
            .collect(),
    )
    .map_err(|error| anyhow::anyhow!("moving coarse grid: {error}"))?;
    let engine = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations,
            tolerance: 1e-6,
            step_multiplier: 1.0,
        },
        // The classical engine passes the warped moving image first.
        mi_metric(moving_range, fixed_range)?,
    );
    let result = engine
        .affine_registration_mutual_info(&moving_coarse, &fixed_coarse, &AffineTransform::IDENTITY)
        .map_err(|error| anyhow::anyhow!("affine MI registration: {error}"))?;
    drop(moving_coarse);

    let mut accepted = (initial, baseline_mi, baseline_mi);
    if result.transform != AffineTransform::IDENTITY {
        let refined = compose_refinement(&initial, &result.transform);
        // Score the exact production map against the original moving image.
        // Sampling the already-warped coarse image can give a different score.
        let projected = projected_block_means(secondary, coarse_shape, &refined);
        for (selected, value) in common.iter_mut().zip(&projected) {
            *selected &= value.is_finite();
        }
        if has_support(&common, minimum_support) {
            let before = normalized_mi(&metric, fixed, &baseline, &common)?;
            let after = normalized_mi(&metric, fixed, &projected, &common)?;
            if after > before + MI_TOLERANCE {
                accepted = (refined, before, after);
            }
        }
    }
    let (transform, mi_before, mi_after) = accepted;
    ensure!(
        mi_after > MI_TOLERANCE,
        "atlas registration found no informative alignment"
    );

    let mut moved = vec![0.0_f32; fixed_count];
    resample_flat(
        &secondary.data,
        secondary.shape,
        &mut moved,
        primary.shape,
        &transform,
    );

    let mut metadata = Box::<ritk_io::DicomReadMetadata>::default();
    metadata.frame_of_reference_uid = primary
        .metadata
        .as_deref()
        .and_then(|meta| meta.frame_of_reference_uid);

    Ok(AtlasOverlayOutcome {
        transform: transform.0,
        mi_before,
        mi_after,
        iterations: result.quality.iterations,
        resampled: LoadedVolume {
            data: Arc::new(moved),
            shape: primary.shape,
            channels: 1,
            spacing: primary.spacing,
            origin: primary.origin,
            direction: primary.direction,
            metadata: Some(metadata),
            acquired_planes: crate::AcquiredPlanes::Unqualified,
            source: secondary.source.clone(),
            modality: secondary.modality,
            patient_name: secondary.patient_name.clone(),
            patient_id: secondary.patient_id.clone(),
            study_date: secondary.study_date,
            series_description: secondary.series_description.clone(),
            series_time: secondary.series_time,
            patient_weight_kg: secondary.patient_weight_kg,
            injected_dose_bq: secondary.injected_dose_bq,
            radionuclide_half_life_s: secondary.radionuclide_half_life_s,
            radiopharmaceutical_start_time: secondary.radiopharmaceutical_start_time,
            decay_correction: secondary.decay_correction,
            padding: ritk_io::StoredPaddingMask::new(0),
        },
    })
}

fn validate_volume(volume: &LoadedVolume) -> Result<usize> {
    ensure!(
        volume.shape.iter().all(|&extent| extent > 0),
        "image shape is degenerate"
    );
    let count = voxel_count(volume.shape)?;
    ensure!(
        count == volume.data.len(),
        "image shape does not match its voxel count"
    );
    ensure!(
        volume.data.iter().all(|value| value.is_finite()),
        "image contains non-finite samples"
    );
    Ok(count)
}

fn voxel_count(shape: [usize; 3]) -> Result<usize> {
    shape
        .into_iter()
        .try_fold(1, usize::checked_mul)
        .context("voxel count overflow")
}

fn has_support(mask: &[bool], minimum: usize) -> bool {
    mask.iter()
        .filter(|&&selected| selected)
        .take(minimum)
        .count()
        == minimum
}

fn intensity_range(values: &[f64], mask: &[bool]) -> Result<IntensityRange> {
    let (min, max) = values
        .iter()
        .zip(mask)
        .filter_map(|(&value, &selected)| selected.then_some(value))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    IntensityRange::try_new(min, max).map_err(|error| anyhow::anyhow!("{error}"))
}

fn mi_metric(fixed: IntensityRange, moving: IntensityRange) -> Result<MutualInformationMetric> {
    MutualInformationMetric::with_ranges(
        MutualInformationMetric::default().bins(),
        fixed,
        moving,
        NmiNormalization::JointEntropy,
        HistogramEstimator::Discrete,
    )
    .map_err(|error| anyhow::anyhow!("{error}"))
}

fn normalized_mi(
    metric: &MutualInformationMetric,
    fixed: &[f64],
    moving: &[f64],
    mask: &[bool],
) -> Result<f64> {
    let score = metric
        .compute_masked_samples(fixed, moving, Some(mask))
        .map_err(|error| anyhow::anyhow!("registration MI: {error}"))?;
    // Convert (Hf + Hm) / Hjoint to 2 MI / (Hf + Hm). A degenerate joint
    // histogram reports zero with this estimator and supplies no evidence.
    Ok(if score > 1.0 { 2.0 - 2.0 / score } else { 0.0 })
}

/// Nearest-neighbour resample of `moving` onto `out_shape`.
///
/// `fixed_to_moving` maps fixed-grid voxels to moving voxels (the engine
/// convention `out[x] = moving[T(x)]`). Out-of-field samples are zero.
///
/// This is the workhorse behind [`register_secondary_to_primary`] and is
/// public so its throughput is directly benchmarked (`benches/atlas_resample.rs`).
///
/// Parallelized over output z-slices with moirai (house pattern from
/// `ritk_registration::deformable_field_ops::warp`): every output voxel is a
/// pure function of the immutable input, so slices write to disjoint ranges
/// with no synchronization.
///
/// # Errors
///
/// Returns an error when the input uses non-contiguous storage or the output
/// buffer length does not match the requested shape.
pub fn resample_nearest(
    moving: &Array3<f64>,
    out_shape: [usize; 3],
    fixed_to_moving: &[f64; 16],
) -> Result<Array3<f64>> {
    let moving_flat = moving
        .as_slice()
        .context("resample input must be contiguous")?;
    let moving_shape = moving.shape();
    let mut out = vec![0.0_f64; voxel_count(out_shape)?];
    resample_flat(
        moving_flat,
        moving_shape,
        &mut out,
        out_shape,
        &AffineTransform(*fixed_to_moving),
    );
    Array3::from_shape_vec(out_shape, out)
        .map_err(|error| anyhow::anyhow!("resample output: {error}"))
}

/// Flat-slice nearest-neighbour resample; the parallel kernel behind
/// [`resample_nearest`].
///
/// Parallelized over output z-slices: every output voxel is a pure function
/// of the immutable input, so slices write to disjoint ranges with no
/// synchronization.
fn resample_flat<T: Copy + Default + Send + Sync>(
    moving: &[T],
    moving_shape: [usize; 3],
    out: &mut [T],
    out_shape: [usize; 3],
    fixed_to_moving: &AffineTransform,
) {
    visit_grid(out, out_shape, |index| {
        nearest_offset(index, moving_shape, fixed_to_moving)
            .map_or_else(T::default, |offset| moving[offset])
    });
}

fn nearest_offset(
    [z, y, x]: [usize; 3],
    [depth, rows, cols]: [usize; 3],
    map: &AffineTransform,
) -> Option<usize> {
    let input = [x, y, z].map(f64::from_count);
    let [x, y, z] = transform_point(&input, map);
    let index = [
        nearest_sample_index(depth, z)?,
        nearest_sample_index(rows, y)?,
        nearest_sample_index(cols, x)?,
    ];
    Some(flat_offset(index, [depth, rows, cols]))
}

fn flat_offset([z, y, x]: [usize; 3], [_, rows, cols]: [usize; 3]) -> usize {
    (z * rows + y) * cols + x
}

/// Block-mean downsample by a factor of two in every axis (remainders dropped).
///
/// Public alongside [`resample_nearest`] so the coarse-grid construction cost
/// is directly benchmarked (`benches/atlas_resample.rs`).
pub fn downsample_half(volume: &Array3<f64>) -> Result<Array3<f64>> {
    let flat = volume
        .as_slice()
        .context("downsample input must be contiguous")?;
    let shape = volume.shape();
    let coarse_shape = shape.map(|extent| extent / SHRINK);
    let coarse = block_means(coarse_shape, |index| Some(flat[flat_offset(index, shape)]));
    Array3::from_shape_vec(coarse_shape, coarse)
        .map_err(|error| anyhow::anyhow!("downsample output: {error}"))
}

fn projected_block_means(
    moving: &LoadedVolume,
    coarse_shape: [usize; 3],
    transform: &AffineTransform,
) -> Vec<f64> {
    block_means(coarse_shape, |index| {
        nearest_offset(index, moving.shape, transform).map(|offset| f64::from(moving.data[offset]))
    })
}

/// Fuse projection and averaging to avoid allocating a full-resolution
/// intermediate. Only complete blocks participate in the acceptance metric.
fn block_means(
    coarse_shape: [usize; 3],
    sample: impl Fn([usize; 3]) -> Option<f64> + Sync,
) -> Vec<f64> {
    let mut coarse = vec![0.0; coarse_shape.into_iter().product()];
    visit_grid(&mut coarse, coarse_shape, |index| {
        block_mean(index, &sample).unwrap_or(f64::NAN)
    });
    coarse
}

fn block_mean(index: [usize; 3], sample: impl Fn([usize; 3]) -> Option<f64>) -> Option<f64> {
    let [z, y, x] = index.map(|coordinate| coordinate * SHRINK);
    let mut sum = 0.0;
    for dz in 0..SHRINK {
        for dy in 0..SHRINK {
            for dx in 0..SHRINK {
                sum += sample([z + dz, y + dy, x + dx])?;
            }
        }
    }
    Some(sum / f64::from_count(SHRINK.pow(3)))
}

fn visit_grid<T: Send>(
    out: &mut [T],
    [_, rows, cols]: [usize; 3],
    value: impl Fn([usize; 3]) -> T + Sync,
) {
    if out.is_empty() {
        return;
    }
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        out,
        rows * cols,
        |z, slice| {
            for (y, row) in slice.chunks_exact_mut(cols).enumerate() {
                for (x, sample) in row.iter_mut().enumerate() {
                    *sample = value([z, y, x]);
                }
            }
        },
    );
}

#[cfg(test)]
#[path = "tests_atlas_overlay.rs"]
mod tests;
