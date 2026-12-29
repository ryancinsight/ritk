//! Per-label intensity statistics over a labeled segmentation map.
//!
//! # Mathematical Specification
//!
//! Given a label map L and intensity image I with identical shape [Z, Y, X]:
//!
//! For each non-zero label k in {1, 2, ..., K}:
//! - V_k = { I(x) : L(x) = k }
//! - count_k  = |V_k|
//! - min_k    = min(V_k)
//! - max_k    = max(V_k)
//! - mean_k   = (1/count_k) * sum_{v in V_k} v
//! - std_k    = sqrt( (1/count_k) * sum_{v in V_k} (v - mean_k)^2 )  (population std)
//!
//! Background (label 0) is excluded from results.
//!
//! # Complexity
//! Single O(N) parallel pass that splits the labels into runs of equal label;
//! one HashMap lookup per run (not per voxel) folds the run's contiguous
//! intensity slice into (min, max, sum, sum_sq, count).
//!
//! # Reference
//! ITK LabelStatisticsImageFilter -- per-label min, max, mean, sigma, count.

use coeus_core::CpuAddressableStorage;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::extract_vec_infallible;
use std::collections::HashMap;
use std::ops::Range;

use crate::runs::for_each_label_run;
use crate::StatisticsError;

/// Intensity statistics for a single label region.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelIntensityStatistics {
    /// Integer label index (>= 1); background (0) is excluded.
    pub label: u32,
    /// Number of voxels carrying this label.
    pub count: usize,
    /// Minimum intensity value within this label region.
    pub min: f32,
    /// Maximum intensity value within this label region.
    pub max: f32,
    /// Arithmetic mean intensity.
    pub mean: f32,
    /// Standard deviation of intensity with the requested `ddof`
    /// (0 = population, 1 = sample / ITK `LabelStatisticsImageFilter`).
    pub std: f32,
}

/// Compute per-label intensity statistics.
///
/// For each non-zero label in `label_image`, accumulates `min`, `max`, `mean`,
/// and `std` over all voxels of `intensity_image` where `label_image` carries
/// that label.  Background voxels (label = 0) are excluded from results.
///
/// Returns a `Vec<LabelIntensityStatistics>` sorted by label index.
///
/// # Panics
/// Panics if `label_image` and `intensity_image` have different shapes.
pub fn compute_label_intensity_statistics<B: Backend>(
    label_image: &Image<f32, B, 3>,
    intensity_image: &Image<f32, B, 3>,
) -> Vec<LabelIntensityStatistics>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    assert_eq!(
        label_image.shape(),
        intensity_image.shape(),
        "label_image and intensity_image must have identical shapes"
    );

    let (label_vals, _) = extract_vec_infallible(label_image);
    let label_slice: &[f32] = &label_vals;
    let (intensity_vals, _) = extract_vec_infallible(intensity_image);
    let intensity_slice: &[f32] = &intensity_vals;

    compute_label_intensity_statistics_from_slices(label_slice, intensity_slice, 0)
}

/// Compute per-label intensity statistics from pre-extracted flat slices.
///
/// Zero-copy variant: accepts slices directly.  Label values cast to `u32` via
/// truncation; background (label 0) is excluded.
///
/// One parallel pass splits the labels into runs of equal label and folds
/// each run's intensity slice with the same kernel as
/// [`label_intensity_statistics_of_runs`].
///
/// Returns a `Vec<LabelIntensityStatistics>` sorted by label index.
///
/// # Panics
/// Panics if `label_slice` and `intensity_slice` have different lengths.
pub fn compute_label_intensity_statistics_from_slices(
    label_slice: &[f32],
    intensity_slice: &[f32],
    ddof: usize,
) -> Vec<LabelIntensityStatistics> {
    assert_eq!(
        label_slice.len(),
        intensity_slice.len(),
        "label_slice and intensity_slice must have equal length"
    );
    let blocks = label_slice.len().div_ceil(RUN_BLOCK);
    let combined: HashMap<u32, IntensityAccumulator> =
        moirai::fold_reduce_with::<moirai::Adaptive, _, _, _, _>(
            blocks,
            HashMap::new,
            |mut acc, block| {
                let start = block * RUN_BLOCK;
                let end = (start + RUN_BLOCK).min(label_slice.len());
                for_each_label_run(&label_slice[start..end], 0, start, |run, label| {
                    acc.entry(label)
                        .or_insert_with(IntensityAccumulator::new)
                        .add(&intensity_slice[run]);
                });
                acc
            },
            |mut a, b| {
                for (label, partial) in b {
                    a.entry(label)
                        .or_insert_with(IntensityAccumulator::new)
                        .merge(&partial);
                }
                a
            },
        );
    let mut result: Vec<LabelIntensityStatistics> = combined
        .into_iter()
        .map(|(label, acc)| acc.finish(label, ddof))
        .collect();
    result.sort_by_key(|s| s.label);
    result
}

/// Intensity statistics of the voxels in `runs`, flat ranges into
/// `intensity` (`StatisticsLabelMapFilter` on one label object's lines);
/// `None` when the runs hold no voxel.
///
/// Runs must be disjoint: a voxel in two runs counts twice, as a line does in
/// an unoptimized `itk::LabelObject`. `mean` and `std` match
/// [`compute_label_intensity_statistics_from_slices`] on the same voxels up
/// to the order of the `f64` sums (exactly, for values whose sums are exact).
///
/// # Errors
/// [`StatisticsError::RunOutOfBounds`] if a non-empty run ends past
/// `intensity`.
pub fn label_intensity_statistics_of_runs(
    label: u32,
    runs: impl IntoIterator<Item = Range<usize>>,
    intensity: &[f32],
    ddof: usize,
) -> Result<Option<LabelIntensityStatistics>, StatisticsError> {
    let mut acc = IntensityAccumulator::new();
    for run in runs.into_iter().filter(|run| !run.is_empty()) {
        let values = intensity
            .get(run.clone())
            .ok_or(StatisticsError::RunOutOfBounds {
                start: run.start,
                end: run.end,
                len: intensity.len(),
            })?;
        acc.add(values);
    }
    Ok((acc.count > 0).then(|| acc.finish(label, ddof)))
}

/// Voxels per parallel work item of the slice path; runs split at block
/// boundaries, which only adds a run per block.
const RUN_BLOCK: usize = 1 << 14;

/// Running min, max, `f64` sum and sum of squares, and count of one label.
#[derive(Debug, Clone, Copy)]
struct IntensityAccumulator {
    min: f32,
    max: f32,
    sum: f64,
    sum_sq: f64,
    count: usize,
}

impl IntensityAccumulator {
    const fn new() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            sum: 0.0,
            sum_sq: 0.0,
            count: 0,
        }
    }

    /// Fold one run's contiguous intensity values.
    fn add(&mut self, values: &[f32]) {
        for &value in values {
            let wide = f64::from(value);
            self.min = self.min.min(value);
            self.max = self.max.max(value);
            self.sum += wide;
            self.sum_sq += wide * wide;
        }
        self.count += values.len();
    }

    fn merge(&mut self, other: &Self) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
        self.sum += other.sum;
        self.sum_sq += other.sum_sq;
        self.count += other.count;
    }

    fn finish(self, label: u32, ddof: usize) -> LabelIntensityStatistics {
        let n = self.count as f64;
        let mean_wide = self.sum / n;
        // Σ(v − mean)² = Σv² − n·mean²; .max(0.0) absorbs f64 cancellation.
        let sum_sq_dev = (self.sum_sq - n * mean_wide * mean_wide).max(0.0);
        // numpy-style ddof: divisor = count − ddof (0 = population, 1 = sample).
        let denom = self.count.saturating_sub(ddof);
        let std = if denom == 0 {
            0.0
        } else {
            (sum_sq_dev / denom as f64).sqrt() as f32
        };
        LabelIntensityStatistics {
            label,
            count: self.count,
            min: self.min,
            max: self.max,
            mean: mean_wide as f32,
            std,
        }
    }
}

#[cfg(test)]
#[path = "tests_label_statistics.rs"]
mod tests;
