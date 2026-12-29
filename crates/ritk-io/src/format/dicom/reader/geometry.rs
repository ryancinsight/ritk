//! Geometric utility functions for DICOM slice orientation and spacing analysis.

use aequitas::systems::si::{
    dimensions::Length as LengthDimension, quantities::Length, units::Millimeter,
};
use aequitas::unit::LinearUnit;

use super::types::DicomSliceMetadata;

/// Separation at or below which two successive plane centres are the same plane.
///
/// The value is `1e-4` mm, the reader's slice-gap tolerance. Patient-stack
/// collinearity uses this same length rather than a second literal.
pub const COLLINEAR_TOLERANCE: Length =
    Length::from_base(1.0e-4 * <Millimeter as LinearUnit<LengthDimension>>::SCALE);

/// Maximum component-wise deviation from a common in-plane basis.
const IOP_CONSISTENCY_THRESHOLD: f64 = 1e-4;

/// Maximum component-wise PixelSpacing deviation (mm) accepted as DS rounding.
///
/// PixelSpacing is a Decimal String (PS3.5 §6.2, at most 16 characters), so
/// one spacing may be encoded `0.48828125` on one slice and `0.488281` on
/// another.
pub(crate) const PIXEL_SPACING_CONSISTENCY_THRESHOLD: f64 = 1e-4;

/// Whether two ImageOrientationPatient values are one in-plane basis up to
/// DS rounding, by the tolerance [`first_orientation_mismatch`] applies when
/// it accepts a stack. A non-finite component never matches.
pub(in crate::format::dicom) fn same_orientation(a: [f64; 6], b: [f64; 6]) -> bool {
    within(&a, &b, IOP_CONSISTENCY_THRESHOLD)
}

/// Whether two PixelSpacing pairs agree up to DS rounding
/// ([`PIXEL_SPACING_CONSISTENCY_THRESHOLD`]). A non-finite value never matches.
pub(in crate::format::dicom) fn same_pixel_spacing(a: [f64; 2], b: [f64; 2]) -> bool {
    within(&a, &b, PIXEL_SPACING_CONSISTENCY_THRESHOLD)
}

fn within(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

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

/// Distance to the line through the reconstruction origin along a unit
/// slice normal. The cross product removes only the along-normal component.
/// Use base lengths throughout and a scaled norm to avoid squaring overflow.
pub(in crate::format::dicom) fn transverse_offset(
    origin: [Length; 3],
    position: [Length; 3],
    normal: [f64; 3],
) -> Length {
    let delta = std::array::from_fn(|i| (position[i] - origin[i]).into_base());
    let [x, y, z] = cross(delta, normal);
    Length::from_base(x.hypot(y).hypot(z))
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

/// Geometry that cannot describe consecutive planes on a single spatial axis.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SliceSpacingError {
    /// Two successive plane centres coincide to within 0.0001 mm along the normal.
    #[error("DICOM slices {first} and {second} share a slice position; select one acquisition, echo or temporal stack")]
    Coincident {
        /// Index of the first plane in spatial order.
        first: usize,
        /// Index of the second plane in spatial order.
        second: usize,
    },
    /// Projected positions must be finite and in increasing order.
    #[error("invalid or unordered DICOM slice position at index {index}")]
    InvalidPosition {
        /// Index of the offending plane.
        index: usize,
    },
}

pub(in crate::format::dicom) fn validate_plane_gap(
    gap_mm: f64,
    first: usize,
) -> Result<(), SliceSpacingError> {
    let second = first + 1;
    if Length::from_unit::<Millimeter>(gap_mm.abs()) <= COLLINEAR_TOLERANCE {
        return Err(SliceSpacingError::Coincident { first, second });
    }
    if !gap_mm.is_finite() || gap_mm < 0.0 {
        return Err(SliceSpacingError::InvalidPosition { index: second });
    }
    Ok(())
}

/// Analyze per-slice projected positions for spacing uniformity.
///
/// # Precondition
/// `positions` is sorted ascending; `positions.len() >= 2`.
pub(in crate::format::dicom) fn analyze_slice_spacing(
    positions: &[f64],
) -> Result<SliceGeometryReport, SliceSpacingError> {
    debug_assert!(positions.len() >= 2, "need >= 2 positions");
    let gaps = || positions.windows(2).map(|pair| pair[1] - pair[0]);
    let mut sorted_gaps = Vec::with_capacity(positions.len() - 1);
    for (index, gap) in gaps().enumerate() {
        validate_plane_gap(gap, index)?;
        sorted_gaps.push(gap);
    }
    sorted_gaps.sort_unstable_by(f64::total_cmp);
    let nominal = if sorted_gaps.len().is_multiple_of(2) {
        let mid = sorted_gaps.len() / 2;
        sorted_gaps[mid - 1].midpoint(sorted_gaps[mid])
    } else {
        sorted_gaps[sorted_gaps.len() / 2]
    };

    let mut max_rel_dev = 0.0_f64;
    let mut missing_between = Vec::new();
    for (i, g) in gaps().enumerate() {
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
    Ok(SliceGeometryReport {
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
    })
}

pub(in crate::format::dicom) use super::resampling::{
    resample_frames_and_padding, resample_frames_linear, resampled_frame_count,
};
pub use super::resampling::{SliceProvenance, SliceSource};

#[cfg(test)]
pub(in crate::format::dicom) use super::resampling::resample_frames_with_provenance;
