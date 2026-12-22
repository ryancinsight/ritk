//! Physical planes in canonical volume order, independent of the browse permutation.

use aequitas::systems::si::{
    dimensions::Angle as AngleDimension,
    quantities::{Angle, Length},
    units::{Degree, Millimeter, Radian},
};
use aequitas::unit::LinearUnit;
use ritk_spatial::Vector3;

use crate::geometry::{length_mm, PixelSpacing};
use crate::loaded_volume::{LoadedVolume, READER_ORIENTATION_DIRECTION_TOLERANCE};

/// Automatic linking uses the inclusive five-degree limit of RadiAnt's
/// automatic synchronization mode. Opposite normal directions describe
/// the same plane orientation.
const AUTOMATIC_ANGLE: Angle = degrees(5.0);

/// Manual anchors admit a wider dihedral than automatic synchronization.
const ANCHOR_ANGLE: Angle = degrees(30.0);

/// Collinearity budget shared with the reader's coincident-plane separation.
const COLLINEAR_TOLERANCE: Length = ritk_io::COLLINEAR_TOLERANCE;

/// `Angle::from_unit::<Degree>` is not `const`, so the degree scale is applied
/// with the unit's own coefficient.
const fn degrees(value: f64) -> Angle {
    Angle::from_base(value * <Degree as LinearUnit<AngleDimension>>::SCALE)
}

#[derive(Debug)]
pub(crate) struct PatientStack {
    study: Box<str>,
    frame: Box<str>,
    normal: Vector3,
    column: Vector3,
    row: Vector3,
    half_extent: [f64; 2],
    half_thickness: Vec<Option<Length>>,
    pixel_spacing: Vec<PixelSpacing>,
    pub(crate) anchor: Option<usize>,
    origins: Option<Vec<bisector::Origin>>,
    centers: Vec<Vector3>,
    distances: Vec<Length>,
}

impl PatientStack {
    pub(crate) fn from_volume(volume: &LoadedVolume) -> Option<Self> {
        if matches!(
            volume.acquired_planes,
            crate::AcquiredPlanes::MosaicPreview | crate::AcquiredPlanes::Mosaic
        ) {
            return None;
        }
        let meta = volume.metadata.as_ref()?;
        let (study, frame) = meta.common_spatial_reference()?;
        let [depth, rows, cols] = volume.shape;
        if depth == 0
            || depth
                != meta
                    .slice_sources
                    .as_ref()
                    .map_or(meta.slices.len(), Vec::len)
            || rows == 0
            || cols == 0
            || meta.enhanced_pet_selection.is_some()
        {
            return None;
        }
        let orientation = meta.slices[0].image_orientation_patient?;
        let col = Vector3::new([orientation[0], orientation[1], orientation[2]]);
        let row = Vector3::new([orientation[3], orientation[4], orientation[5]]);
        // Use the reader's direction-cosine tolerance for rounded DICOM DS values.
        if (col.norm() - 1.0).abs() > READER_ORIENTATION_DIRECTION_TOLERANCE
            || (row.norm() - 1.0).abs() > READER_ORIENTATION_DIRECTION_TOLERANCE
            || col.dot(&row).abs() > READER_ORIENTATION_DIRECTION_TOLERANCE
        {
            return None;
        }
        let mut normal = col.cross(&row).normalized()?;
        let half_rows = f64::from(u32::try_from(rows - 1).ok()?) / 2.0;
        let half_cols = f64::from(u32::try_from(cols - 1).ok()?) / 2.0;
        let mut pixel_spacing = Vec::with_capacity(depth);
        let mut centers = Vec::with_capacity(depth);
        for slice in &meta.slices {
            if slice.image_orientation_patient? != orientation {
                return None;
            }
            let [row_spacing, column_spacing] = slice.pixel_spacing?;
            let spacing = PixelSpacing {
                row: row_spacing,
                column: column_spacing,
            };
            let row_mm = length_mm(spacing.row);
            let column_mm = length_mm(spacing.column);
            if !(row_mm.is_finite() && row_mm > 0.0 && column_mm.is_finite() && column_mm > 0.0) {
                return None;
            }
            let center = Vector3::new(slice.image_position_patient?.map(length_mm))
                + col * (column_mm * half_cols)
                + row * (row_mm * half_rows);
            if !center.as_slice().iter().all(|v| v.is_finite()) {
                return None;
            }
            centers.push(center);
            pixel_spacing.push(spacing);
        }
        // Orient the search coordinate along physical indices, including reversed stacks.
        if centers
            .get(1)
            .is_some_and(|c| (*c - centers[0]).dot(&normal) < 0.0)
        {
            normal = -normal;
        }
        let distances: Vec<_> = centers
            .iter()
            .map(|c| Length::from_unit::<Millimeter>((*c - centers[0]).dot(&normal)))
            .collect();
        if !distances
            .windows(2)
            .all(|pair| pair[1].as_base().is_finite() && pair[1] > pair[0])
        {
            return None;
        }
        let mut stack = Self {
            study: study.into(),
            frame: frame.into(),
            normal,
            column: col,
            row,
            half_extent: [half_cols + 0.5, half_rows + 0.5],
            half_thickness: meta
                .slices
                .iter()
                .map(|s| {
                    s.slice_thickness.and_then(|thickness| {
                        let half = thickness / 2.0;
                        let metres = *half.as_base();
                        (metres.is_finite() && metres > 0.0).then_some(half)
                    })
                })
                .collect(),
            pixel_spacing,
            anchor: None,
            origins: bisector::Origin::measured(meta),
            centers,
            distances,
        };
        if let Some(sources) = &meta.slice_sources {
            stack.apply_reconstruction(sources, volume)?;
        }
        Some(stack)
    }

    pub(crate) fn corresponding_slice(&self, index: usize, target: &Self) -> Option<usize> {
        if !self.can_link(target) {
            return None;
        }
        let position = Length::from_unit::<Millimeter>(
            (*self.centers.get(index)? - target.centers[0]).dot(&target.normal),
        );
        let plane = target.nearest(position)?;
        Some(
            if self.bisects_previous(index, target, plane) == Some(true) {
                plane - 1
            } else {
                plane
            },
        )
    }

    pub(crate) fn can_link(&self, target: &Self) -> bool {
        self.distances.len() > 1
            && target.distances.len() > 1
            && self.study == target.study
            && self.frame == target.frame
            && self.within_angle(target, AUTOMATIC_ANGLE)
    }

    /// `limit` is the inclusive acute angle between the unit plane normals.
    ///
    /// Both normals are unit length, so `cos` of the acute angle is the
    /// absolute dot product. Cosine is decreasing on `[0, π/2]`.
    fn within_angle(&self, target: &Self, limit: Angle) -> bool {
        let cosine = limit.in_unit::<Radian>().cos();
        self.normal.dot(&target.normal).abs() >= cosine
    }

    pub(crate) fn can_anchor(&self, target: &Self) -> bool {
        self.distances.len() > 1
            && target.distances.len() > 1
            && self.within_angle(target, ANCHOR_ANGLE)
    }

    /// Reader-chosen slices establish corresponding origins. Transfer signed
    /// travel along the stack normals in millimetres. The sign accounts for
    /// reversed acquisitions. This rule works in either direction and requires
    /// no common patient-space origin or inferred inter-study registration.
    pub(crate) fn anchored_slice(&self, index: usize, target: &Self) -> Option<usize> {
        if !self.can_anchor(target) {
            return None;
        }
        let travel = *self.distances.get(index)? - *self.distances.get(self.anchor?)?;
        let direction = self.normal.dot(&target.normal).signum();
        target.nearest(*target.distances.get(target.anchor?)? + travel * direction)
    }

    /// Each slice owns the interval between adjacent midplanes. At equal
    /// distance the lower physical index wins. Do not extrapolate beyond
    /// the outer half gap at either end of the acquisition.
    fn nearest(&self, position: Length) -> Option<usize> {
        let position_mm = length_mm(position);
        let distances_mm = |index: usize| length_mm(self.distances[index]);
        let last = self.distances.len() - 1;
        if !position_mm.is_finite()
            || position_mm < -distances_mm(1) / 2.0
            || position_mm - distances_mm(last)
                > (distances_mm(last) - distances_mm(last - 1)) / 2.0
        {
            return None;
        }
        Some(self.closest(position))
    }

    pub(super) fn closest(&self, position: Length) -> usize {
        let position_mm = length_mm(position);
        let upper = self
            .distances
            .partition_point(|distance| length_mm(*distance) < position_mm);
        if upper == 0 {
            return 0;
        }
        if upper == self.distances.len()
            || position_mm - length_mm(self.distances[upper - 1])
                <= length_mm(self.distances[upper]) - position_mm
        {
            upper - 1
        } else {
            upper
        }
    }
}

mod bisector;
pub(crate) mod cursor;
mod reference;
mod reformat;
pub(crate) use reference::PlaneTrace;

#[cfg(test)]
mod tests;
