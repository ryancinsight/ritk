//! Geometric utility functions for DICOM slice orientation and spacing analysis.

use super::types::DicomSliceMetadata;

/// Maximum component-wise deviation from a common in-plane basis.
const IOP_CONSISTENCY_THRESHOLD: f64 = 1e-4;

/// Locate a known orientation that differs from the first known orientation.
///
/// A single affine volume has one pair of in-plane axes. Comparing both axes
/// also detects in-plane rotations that leave the cross-product normal equal.
pub(super) fn first_orientation_mismatch(slices: &[DicomSliceMetadata]) -> Option<(usize, f64)> {
    let mut orientations = slices.iter().enumerate().filter_map(|(index, slice)| {
        slice
            .image_orientation_patient
            .map(|orientation| (index, orientation))
    });
    let (_, reference) = orientations.next()?;
    orientations.find_map(|(index, orientation)| {
        let max_deviation = reference
            .iter()
            .zip(orientation)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0.0_f64, f64::max);
        (max_deviation > IOP_CONSISTENCY_THRESHOLD).then_some((index, max_deviation))
    })
}

/// Compute the cross product of two 3-vectors.
#[inline]
pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Relative deviation threshold above which adjacent-pair spacing is non-uniform (1%).
pub(super) const NONUNIFORM_SPACING_THRESHOLD: f64 = 0.01;

/// Gap multiple above which an adjacent pair indicates missing slices (1.5×).
pub(super) const MISSING_SLICE_GAP_FACTOR: f64 = 1.5;

/// Normalize a 3-vector; returns `None` when the vector length is < 1e-10.
#[inline]
pub(in crate::format::dicom) fn normalize(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-10 {
        None
    } else {
        Some([v[0] / len, v[1] / len, v[2] / len])
    }
}

/// Dot product of two 3-vectors.
#[inline]
pub(in crate::format::dicom) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Compute the normalized slice normal from ImageOrientationPatient.
///
/// Given IOP = [rx, ry, rz, cx, cy, cz], the slice normal is:
///   NÌ‚ = normalize(cross([rx, ry, rz], [cx, cy, cz]))
///
/// Returns `None` for degenerate IOP.
pub(in crate::format::dicom) fn slice_normal_from_iop(iop: [f64; 6]) -> Option<[f64; 3]> {
    let r = [iop[0], iop[1], iop[2]];
    let c = [iop[3], iop[4], iop[5]];
    normalize(cross(r, c))
}

/// Spacing uniformity classification for a DICOM series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::format::dicom) enum SpacingUniformity {
    /// All inter-slice gaps are within the uniformity threshold.
    Uniform,
    /// At least one gap deviates beyond `NONUNIFORM_SPACING_THRESHOLD`.
    Nonuniform,
}

/// Slice coverage classification for a DICOM series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::format::dicom) enum SliceCoverage {
    /// No gap larger than 1.5 × nominal spacing detected.
    Complete,
    /// One or more gaps larger than 1.5 × nominal spacing detected.
    HasMissingSlices,
}

/// Result of analyzing per-slice spacing uniformity.
///
/// Derived from sorted projected positions `p[0] ≤ p[1] ≤ … ≤ p[N-1]`:
/// - `gaps[i] = p[i+1] - p[i]`
/// - nominal_spacing = median(gaps)
/// - `max_relative_deviation = max_i |gaps[i] - nominal| / nominal`
/// - `missing_between`: indices `i` where `gaps[i] > 1.5 × nominal`
#[derive(Debug, Clone)]
pub(in crate::format::dicom) struct SliceGeometryReport {
    pub nominal_spacing: f64,
    pub max_relative_deviation: f64,
    pub missing_between: Vec<usize>,
    pub spacing_uniformity: SpacingUniformity,
    pub slice_coverage: SliceCoverage,
}

/// Analyze per-slice projected positions for spacing uniformity.
///
/// # Precondition
/// `positions` is sorted ascending; `positions.len() >= 2`.
pub(in crate::format::dicom) fn analyze_slice_spacing(positions: &[f64]) -> SliceGeometryReport {
    debug_assert!(positions.len() >= 2, "need >= 2 positions");
    let n = positions.len();
    let gaps: Vec<f64> = (0..n - 1)
        .map(|i| positions[i + 1] - positions[i])
        .collect();

    let mut sorted_gaps = gaps.clone();
    sorted_gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let nominal = if sorted_gaps.len().is_multiple_of(2) {
        let mid = sorted_gaps.len() / 2;
        (sorted_gaps[mid - 1] + sorted_gaps[mid]) / 2.0
    } else {
        sorted_gaps[sorted_gaps.len() / 2]
    };

    if nominal <= 0.0 || !nominal.is_finite() {
        return SliceGeometryReport {
            nominal_spacing: 1.0,
            max_relative_deviation: 0.0,
            missing_between: Vec::new(),
            spacing_uniformity: SpacingUniformity::Uniform,
            slice_coverage: SliceCoverage::Complete,
        };
    }

    let mut max_rel_dev = 0.0_f64;
    let mut missing_between = Vec::new();
    for (i, &g) in gaps.iter().enumerate() {
        let rel_dev = (g - nominal).abs() / nominal;
        if rel_dev > max_rel_dev {
            max_rel_dev = rel_dev;
        }
        if g > MISSING_SLICE_GAP_FACTOR * nominal {
            missing_between.push(i);
        }
    }

    let has_missing_slices = !missing_between.is_empty();
    let is_nonuniform = max_rel_dev > NONUNIFORM_SPACING_THRESHOLD;
    SliceGeometryReport {
        nominal_spacing: nominal,
        max_relative_deviation: max_rel_dev,
        missing_between,
        spacing_uniformity: if is_nonuniform {
            SpacingUniformity::Nonuniform
        } else {
            SpacingUniformity::Uniform
        },
        slice_coverage: if has_missing_slices {
            SliceCoverage::HasMissingSlices
        } else {
            SliceCoverage::Complete
        },
    }
}

pub(in crate::format::dicom) use super::resampling::{
    resample_frames_linear, resample_frames_with_provenance, resampled_frame_count,
};
pub use super::resampling::SliceProvenance;
