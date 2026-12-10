//! Atlas-overlay registration tool.
//!
//! Registers the compare (secondary) volume onto the primary grid with the
//! classical affine MI engine and returns a fused-ready volume that shares
//! the primary grid exactly, so `crate::render::fusion::render_fused_slice`
//! accepts the pair.
//!
//! The pipeline mirrors `examples/atlas_overlay.rs` (which calls this
//! function): identity resample of the moving volume onto the fixed grid,
//! block-mean downsample of both to a coarse grid, affine MI registration on
//! the coarse pair, exact scaling of the voxel-space transform back to full
//! resolution, and a final nearest-neighbour resample. Affine (9 DOF with
//! anisotropic scales) is required because clinical pairs routinely differ
//! in voxel spacing; a rigid model cannot absorb that scale gap in voxel
//! space.
//!
//! The output carries the primary frame of reference: when the primary has a
//! frame-of-reference UID it is stamped onto the output, otherwise the output
//! is left without one so the fusion validator accepts the pair through its
//! identical-geometry arm.

use anyhow::{ensure, Context, Result};
use eunomia::FloatElement;
use gaia_cartesian::nearest_sample_index;
use leto::Array3;
use ritk_registration::classical::engine::config::ClassicalConfig;
use ritk_registration::classical::spatial::transform_point;
use ritk_registration::classical::ImageRegistration;
use ritk_registration::classical::MutualInformationMetric;
use ritk_registration::AffineTransform;
use std::sync::Arc;

use super::super::LoadedVolume;

const SHRINK: usize = 2;

/// Outcome of registering the compare volume onto the primary grid.
#[derive(Debug)]
pub struct AtlasOverlayOutcome {
    /// Full-resolution voxel-space transform mapping fixed voxels to moving
    /// voxels (`out[x] = moving[T(x)]`, the registration engine convention).
    pub transform: [f64; 16],
    /// Coarse-grid mutual information before registration (identity).
    pub mi_before: f64,
    /// Coarse-grid mutual information after registration.
    pub mi_after: f64,
    /// Hill-climbing iterations executed.
    pub iterations: usize,
    /// Moving volume resampled onto the primary grid and geometry, fused-ready.
    pub resampled: LoadedVolume,
}

/// Register `secondary` onto the `primary` grid.
///
/// Both volumes must be single-channel with non-degenerate shapes and
/// `max_iterations` must be positive. The returned volume shares the primary
/// shape, spacing, origin, and direction exactly, and carries the primary
/// frame of reference.
///
/// # Errors
///
/// Returns an error for multi-channel input, degenerate shapes, a non-positive
/// iteration budget, or a registration failure from the classical engine. A
/// converged-but-worse MI (the engine only accepts improvements, so this
/// indicates a numerical fault) is also rejected.
pub fn register_secondary_to_primary(
    primary: &LoadedVolume,
    secondary: &LoadedVolume,
    max_iterations: usize,
) -> Result<AtlasOverlayOutcome> {
    ensure!(primary.channels == 1, "primary must be single-channel");
    ensure!(secondary.channels == 1, "secondary must be single-channel");
    ensure!(
        primary.shape.iter().all(|extent| *extent > 0),
        "primary shape is degenerate"
    );
    ensure!(
        secondary.shape.iter().all(|extent| *extent > 0),
        "secondary shape is degenerate"
    );
    ensure!(max_iterations > 0, "iteration budget must be positive");

    let fixed_full = widened_array(&primary.data, primary.shape).context("primary array")?;
    let moving_full = widened_array(&secondary.data, secondary.shape).context("secondary array")?;
    let moving_on_fixed =
        resample_nearest(&moving_full, primary.shape, &AffineTransform::IDENTITY.0)
            .context("identity resample")?;
    let fixed_coarse = downsample_half(&fixed_full).context("fixed coarse grid")?;
    let moving_coarse = downsample_half(&moving_on_fixed).context("moving coarse grid")?;
    ensure!(
        fixed_coarse.shape() == moving_coarse.shape(),
        "coarse pair shares one grid"
    );

    let metric = MutualInformationMetric::default();
    let mi_before = metric
        .compute(&fixed_coarse, &moving_coarse)
        .map_err(|error| anyhow::anyhow!("baseline MI: {error}"))?;
    let engine = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations,
            tolerance: 1e-6,
            step_multiplier: 1.0,
        },
        MutualInformationMetric::default(),
    );
    let result = engine
        .affine_registration_mutual_info(&moving_coarse, &fixed_coarse, &AffineTransform::IDENTITY)
        .map_err(|error| anyhow::anyhow!("affine MI registration: {error}"))?;
    let coarse_t = result.transform.0;
    let moved_coarse = resample_nearest(&moving_coarse, fixed_coarse.shape(), &coarse_t)
        .context("registered coarse resample")?;
    let mi_after = metric
        .compute(&fixed_coarse, &moved_coarse)
        .map_err(|error| anyhow::anyhow!("registered MI: {error}"))?;
    ensure!(
        mi_after + 1e-9 >= mi_before,
        "registration must not reduce coarse-grid MI ({mi_before:.4} -> {mi_after:.4})"
    );

    let full_t = scale_voxel_transform(&coarse_t, 2.0);
    let moved_full = resample_nearest(&moving_full, primary.shape, &full_t)
        .context("full-resolution resample")?;
    let moved_f32: Vec<f32> = moved_full
        .iter()
        .copied()
        .map(|value| value.to_f32())
        .collect();

    // Frame-of-reference rule: inherit the primary UID when present so the
    // fusion validator sees one shared frame; leave it absent otherwise so
    // the identical-geometry arm applies.
    let mut metadata = Box::<ritk_io::DicomReadMetadata>::default();
    metadata.frame_of_reference_uid = primary
        .metadata
        .as_deref()
        .and_then(|meta| meta.frame_of_reference_uid);

    Ok(AtlasOverlayOutcome {
        transform: full_t,
        mi_before,
        mi_after,
        iterations: result.quality.iterations,
        resampled: LoadedVolume {
            data: Arc::new(moved_f32),
            shape: primary.shape,
            channels: 1,
            spacing: primary.spacing,
            origin: primary.origin,
            direction: primary.direction,
            metadata: Some(metadata),
            has_acquired_slice_index: false,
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
        },
    })
}

fn widened_array(values: &[f32], shape: [usize; 3]) -> Result<Array3<f64>> {
    let wide: Vec<f64> = values.iter().copied().map(f64::from).collect();
    Array3::from_shape_vec(shape, wide).map_err(|error| anyhow::anyhow!("Leto shape: {error}"))
}

fn voxel_count(shape: [usize; 3]) -> Result<usize> {
    shape
        .into_iter()
        .try_fold(1, usize::checked_mul)
        .context("voxel count overflow")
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

/// Average complete blocks from a caller-supplied sample lookup.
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

/// Lift a coarse-grid affine through the centres of the averaging blocks.
///
/// For block width `s`, a coarse index `c` represents full index
/// `A(c) = s*c + (s - 1)/2` along each axis. The fixed-to-moving pull map
/// in full indices is `A * T * A^-1`.
fn scale_voxel_transform(transform: &[f64; 16], s: f64) -> [f64; 16] {
    let center = (s - 1.0) / 2.0;
    let mut out = *transform;
    for row in out[..12].chunks_exact_mut(4) {
        let row_sum = row[..3].iter().sum::<f64>();
        row[3] = s * row[3] + center * (1.0 - row_sum);
    }
    out
}

#[cfg(test)]
#[path = "tests_atlas_overlay.rs"]
mod tests;
