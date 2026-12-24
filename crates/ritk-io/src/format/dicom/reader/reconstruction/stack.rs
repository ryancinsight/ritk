//! Measured geometry of an acquired CT plane stack: plane qualification,
//! gantry-tilt shear, trajectory residual and irregular depth (#1570).
//!
//! The measurement reads the scan's per-plane ImagePositionPatient,
//! ImageOrientationPatient and PixelSpacing (DICOM PS3.3 C.7.6.2) before any
//! rectification or depth resampling, so it describes the acquired planes
//! rather than the reconstructed grid.

use aequitas::systems::si::quantities::{Angle, Length};
use aequitas::systems::si::units::{Millimeter, Radian};

use super::super::geometry::{
    analyze_slice_spacing, dot, same_orientation, same_pixel_spacing, slice_normal_from_iop,
    SliceCoverage, SliceGeometryReport, SpacingUniformity,
};
use super::DicomReadMetadata;

/// Nominal (0018,1120) Gantry/Detector Tilt and the measured shear disagree
/// when their magnitudes differ by more than this many degrees.
const NOMINAL_TILT_AGREEMENT_DEG: f64 = 1.0;

/// Geometry of a CT series measured from its acquired planes.
///
/// Every plane must carry ImagePositionPatient, ImageOrientationPatient and
/// PixelSpacing, and all planes must share the first plane's in-plane basis
/// and pitch up to DS rounding (the tolerance the scan applies). The planes
/// are ordered along the slice normal `n = row × column` of that basis.
///
/// The *trajectory* is the straight line through the first and last plane
/// origins. Its in-plane component per mean interval is the shear, which a
/// gantry tilt about the row axis produces along the column axis: plane `k`
/// sits `k·Δz·tan θ` from plane 0 (#1186). The residual is the largest
/// in-plane distance of an origin from that line; table jitter or motion
/// makes it non-zero.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CtStackGeometry {
    /// Number of acquired planes.
    pub plane_count: usize,
    /// Angle between the acquired plane and the patient transverse plane,
    /// `acos |n·S|`.
    pub plane_obliquity: Angle,
    /// Signed shear of the trajectory relative to the slice normal, toward
    /// increasing column index (along the IOP row direction) and increasing
    /// row index (along the IOP column direction).
    pub shear: [Angle; 2],
    /// Angle between the trajectory and the slice normal.
    pub shear_magnitude: Angle,
    /// First (0018,1120) Gantry/Detector Tilt value, when any plane has one.
    pub nominal_gantry_tilt: Option<Angle>,
    /// Whether any nominal tilt magnitude differs from `shear_magnitude` by
    /// more than one degree; `None` when no plane carries the attribute.
    pub nominal_tilt_disagrees: Option<bool>,
    /// Median gap between consecutive planes along the normal. Reconstruction
    /// uses this spacing when it resamples irregular depth.
    pub nominal_spacing: Length,
    /// Smallest and largest gap between consecutive planes along the normal.
    pub spacing_range: [Length; 2],
    /// Largest in-plane distance of a plane origin from the trajectory.
    pub max_trajectory_residual: Length,
    /// Whether gaps differ from the nominal spacing by more than 1 % or a gap
    /// exceeds 1.5 nominal spacings, so reconstruction resamples depth.
    pub irregular_depth: bool,
}

impl CtStackGeometry {
    /// Measure the acquired planes of a scanned CT series.
    ///
    /// Returns `None` for a series whose modality is not `CT`, with fewer
    /// than two planes, with a plane lacking position, orientation or pixel
    /// spacing, whose planes do not share one in-plane basis and pitch, or
    /// whose planes coincide along the normal.
    #[must_use]
    pub fn measure(metadata: &DicomReadMetadata) -> Option<Self> {
        Self::measure_with(metadata, None)
    }

    /// [`Self::measure`], reusing the depth-spacing analysis that
    /// reconstruction already ran on the same planes in scan order.
    pub(super) fn measure_with(
        metadata: &DicomReadMetadata,
        spacing: Option<&SliceGeometryReport>,
    ) -> Option<Self> {
        let slices = &metadata.slices;
        if metadata.modality.as_deref() != Some("CT") || slices.len() < 2 {
            return None;
        }
        let iop = slices[0].image_orientation_patient?;
        let pitch = slices[0].pixel_spacing_mm()?;
        let n = slice_normal_from_iop(iop)?;
        let axes = [[iop[0], iop[1], iop[2]], [iop[3], iop[4], iop[5]]];
        let mut planes = Vec::with_capacity(slices.len());
        for slice in slices {
            let position = slice.image_position_mm()?;
            if !same_orientation(slice.image_orientation_patient?, iop)
                || !same_pixel_spacing(slice.pixel_spacing_mm()?, pitch)
                || !position.iter().all(|x| x.is_finite())
            {
                return None;
            }
            planes.push((dot(position, n), position));
        }
        planes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let analyzed;
        let spacing = if let Some(spacing) = spacing {
            spacing
        } else {
            let depths: Vec<f64> = planes.iter().map(|&(d, _)| d).collect();
            analyzed = analyze_slice_spacing(&depths).ok()?;
            &analyzed
        };
        let count = planes.len();
        let (first_depth, first) = planes[0];
        let intervals = (count - 1) as f64;
        let mean = (planes[count - 1].0 - first_depth) / intervals;
        let step: [f64; 3] =
            std::array::from_fn(|i| (planes[count - 1].1[i] - first[i]) / intervals);
        let mut residual = 0.0_f64;
        let mut range = [f64::INFINITY, 0.0_f64];
        for (k, &(depth, position)) in planes.iter().enumerate() {
            // `(position - first)·n = t·mean` exactly, so the remainder is in-plane.
            let t = (depth - first_depth) / mean;
            let off: [f64; 3] = std::array::from_fn(|i| position[i] - first[i] - step[i] * t);
            residual = residual.max(dot(off, off).sqrt());
            if k > 0 {
                let gap = depth - planes[k - 1].0;
                range = [range[0].min(gap), range[1].max(gap)];
            }
        }
        let drift = axes.map(|axis| dot(step, axis));
        let magnitude = drift[0].hypot(drift[1]).atan2(mean);
        let nominal_tilt_disagrees = slices
            .iter()
            .filter_map(|slice| slice.gantry_tilt_degrees())
            .map(|deg| {
                !deg.is_finite()
                    || (deg.abs() - magnitude.to_degrees()).abs() > NOMINAL_TILT_AGREEMENT_DEG
            })
            .reduce(|a, b| a || b);
        let mm = Length::from_unit::<Millimeter>;
        let rad = Angle::from_unit::<Radian>;
        Some(Self {
            plane_count: count,
            plane_obliquity: rad(n[2].abs().clamp(0.0, 1.0).acos()),
            shear: drift.map(|d| rad(d.atan2(mean))),
            shear_magnitude: rad(magnitude),
            nominal_gantry_tilt: slices.iter().find_map(|slice| slice.gantry_tilt),
            nominal_tilt_disagrees,
            nominal_spacing: mm(spacing.nominal_spacing),
            spacing_range: range.map(mm),
            max_trajectory_residual: mm(residual),
            irregular_depth: spacing.spacing_uniformity == SpacingUniformity::Nonuniform
                || spacing.slice_coverage == SliceCoverage::HasMissingSlices,
        })
    }

    /// The residual-gate tolerance used when the caller gives none:
    /// `min(0.05 mm, 1 % of the nominal spacing)`, the straight-trajectory
    /// bound kwavers applied before this measurement moved into ritk-io.
    #[must_use]
    pub fn default_residual_tolerance(&self) -> Length {
        let spacing = self.nominal_spacing.in_unit::<Millimeter>();
        Length::from_unit::<Millimeter>(0.05_f64.min(0.01 * spacing))
    }
}
