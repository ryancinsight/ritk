//! Geometric utility functions for DICOM slice orientation and spacing analysis.

use super::types::{ClassicPlaneSource, DicomSliceMetadata};
use aequitas::systems::si::{quantities::Length, units::Millimeter};

/// Coincident projected acquisition planes cannot form one spatial stack.
#[derive(Debug, thiserror::Error)]
#[error("DICOM series contains coincident slice positions; select a single acquisition stack")]
pub struct CoincidentSlicePositions;

/// Reject repeated positions independently of file ordering. The absolute
/// tolerance is 0.1 micrometre, expressed in the acquisition coordinate unit.
/// Mixed orientations are handled by the existing orientation admission gate.
pub(super) fn validate_distinct_slice_positions(
    slices: &[DicomSliceMetadata],
) -> Result<(), CoincidentSlicePositions> {
    if first_orientation_mismatch(slices).is_some() {
        return Ok(());
    }
    let Some(normal) = slices
        .iter()
        .find_map(|slice| slice.image_orientation_patient)
        .and_then(slice_normal_from_iop)
    else {
        return Ok(());
    };
    let mut positions: Vec<_> = slices
        .iter()
        .filter_map(|slice| slice.image_position_mm())
        .map(|position| dot(position, normal))
        .filter(|position| position.is_finite())
        .collect();
    positions.sort_by(f64::total_cmp);
    let tolerance = Length::from_unit::<Millimeter>(1e-4);
    if positions.windows(2).any(|pair| {
        Length::from_unit::<Millimeter>(pair[1] - pair[0]) <= tolerance
    }) {
        return Err(CoincidentSlicePositions);
    }
    Ok(())
}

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

/// Resample decoded frames from nonuniform source positions to a uniform grid.
///
/// `decoded_frames` is one contiguous, row-major buffer of `src_positions.len()`
/// fixed-length frames (`decoded_frames.len() == src_positions.len() * frame_len`),
/// never a per-frame allocation; the result is the same flat layout over the
/// resampled frame count.
///
/// # Mathematical specification
///
/// Given sorted source positions p[0..N] and decoded frames src[0..N] (each of
/// length `frame_len`):
/// - `N_target = round((p[N-1] - p[0]) / target_spacing) + 1`
/// - `target[k] = p[0] + k × target_spacing`, k ∈ [0, N_target)
///
/// For each target frame k, locate bracketing source pair (lo, hi) and interpolate:
///   `output[k][j] = (1 - t) × src[lo][j] + t × src[hi][j]`
///
/// Edge cases: clamp to first/last frame; degenerate gap uses frame lo.
pub(in crate::format::dicom) fn resampled_frame_count(
    src_positions: &[f64],
    target_spacing: f64,
) -> usize {
    if src_positions.is_empty() || target_spacing <= 0.0 || !target_spacing.is_finite() {
        return src_positions.len();
    }
    let first = src_positions[0];
    let Some(&last) = src_positions.last() else {
        return src_positions.len();
    };
    let span = last - first;
    if span <= 0.0 || !span.is_finite() {
        return src_positions.len();
    }
    ((span / target_spacing).round() as usize).saturating_add(1)
}

/// Origin of one output plane in a spatial reconstruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SliceProvenance {
    /// Samples come from an acquired frame at this position.
    Acquired,
    /// Samples are linearly interpolated between two acquired frames.
    Interpolated,
    /// Samples are copied from a nearby frame at a different position.
    Copied,
}

pub(in crate::format::dicom) fn resample_frames_linear(
    decoded_frames: &[f32],
    frame_len: usize,
    src_positions: &[f64],
    target_spacing: f64,
) -> Vec<f32> {
    resample_frames_with_provenance(
        decoded_frames,
        frame_len,
        src_positions,
        target_spacing,
        |_| {},
    )
}

pub(in crate::format::dicom) fn resample_frames_with_provenance(
    decoded_frames: &[f32],
    frame_len: usize,
    src_positions: &[f64],
    target_spacing: f64,
    mut record: impl FnMut(SliceProvenance),
) -> Vec<f32> {
    resample_frames_with_sources(decoded_frames, frame_len, src_positions, target_spacing, |source| {
        record(match source {
            ClassicPlaneSource::Acquired(_) => SliceProvenance::Acquired,
            ClassicPlaneSource::Interpolated { .. } => SliceProvenance::Interpolated,
            ClassicPlaneSource::Copied(_) => SliceProvenance::Copied,
        });
    })
}

pub(super) fn resample_frames_with_sources(
    decoded_frames: &[f32],
    frame_len: usize,
    src_positions: &[f64],
    target_spacing: f64,
    mut record: impl FnMut(ClassicPlaneSource),
) -> Vec<f32> {
    debug_assert_eq!(
        decoded_frames.len(),
        frame_len.saturating_mul(src_positions.len())
    );
    let Some((&first, &last)) = src_positions.first().zip(src_positions.last()) else {
        return decoded_frames.to_vec();
    };
    let span = last - first;
    if target_spacing <= 0.0 || !target_spacing.is_finite() || span <= 0.0 || !span.is_finite() {
        for index in 0..src_positions.len() {
            record(ClassicPlaneSource::Acquired(index));
        }
        return decoded_frames.to_vec();
    }
    let n_target = resampled_frame_count(src_positions, target_spacing);
    let mut output = vec![0.0_f32; n_target * frame_len];
    let frame_at = |i: usize| &decoded_frames[i * frame_len..(i + 1) * frame_len];

    // Indexed slicing rather than `chunks_mut(frame_len)`: a degenerate
    // zero-length frame (`frame_len == 0`) makes every output frame empty,
    // which `chunks_mut` cannot express (it panics on a zero chunk size).
    for k in 0..n_target {
        let dest = &mut output[k * frame_len..(k + 1) * frame_len];
        let target_pos = first + k as f64 * target_spacing;
        let idx = src_positions.partition_point(|&p| p <= target_pos);
        if idx == 0 {
            dest.copy_from_slice(frame_at(0));
            record(ClassicPlaneSource::Copied(0));
        } else if idx == src_positions.len() {
            dest.copy_from_slice(frame_at(idx - 1));
            record(if target_pos == last {
                ClassicPlaneSource::Acquired(idx - 1)
            } else {
                ClassicPlaneSource::Copied(idx - 1)
            });
        } else {
            let lo = idx - 1;
            let hi = idx;
            let gap = src_positions[hi] - src_positions[lo];
            if target_pos == src_positions[lo] {
                dest.copy_from_slice(frame_at(lo));
                record(ClassicPlaneSource::Acquired(lo));
            } else if gap < 1e-10 {
                dest.copy_from_slice(frame_at(lo));
                record(ClassicPlaneSource::Copied(lo));
            } else {
                let t = ((target_pos - src_positions[lo]) / gap) as f32;
                record(ClassicPlaneSource::Interpolated { lower: lo, upper: hi, fraction: t });
                let one_minus_t = 1.0_f32 - t;
                for ((d, &a), &b) in dest.iter_mut().zip(frame_at(lo)).zip(frame_at(hi)) {
                    *d = one_minus_t * a + t * b;
                }
            }
        }
    }
    output
}
