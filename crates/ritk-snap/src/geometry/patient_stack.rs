//! Physical planes of a classic DICOM acquisition in displayed slice order.

use crate::loaded_volume::{LoadedVolume, READER_ORIENTATION_DIRECTION_TOLERANCE};
use ritk_spatial::Vector3;

/// Automatic linking uses the inclusive five-degree limit of RadiAnt's
/// automatic synchronization mode. Opposite normal directions describe
/// the same plane orientation.
const AUTOMATIC_ANGLE: f64 = 5.0_f64.to_radians();

#[derive(Debug)]
pub(crate) struct PatientStack {
    study: Box<str>,
    frame: Box<str>,
    normal: Vector3,
    column: Vector3,
    row: Vector3,
    half_extent: [f64; 2],
    half_thickness: Vec<Option<f64>>,
    pixel_spacing: Vec<[f64; 2]>,
    pub(crate) anchor: Option<usize>,
    centers: Vec<Vector3>,
    distances: Vec<f64>,
}

impl PatientStack {
    pub(crate) fn from_volume(volume: &LoadedVolume) -> Option<Self> {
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
            if slice.image_orientation_patient? != orientation
                || slice.gantry_tilt_degrees().is_some_and(|v| v != 0.0)
            {
                return None;
            }
            let [dy, dx] = slice.pixel_spacing_mm()?;
            if ![dy, dx].iter().all(|v| v.is_finite() && *v > 0.0) {
                return None;
            }
            let center = Vector3::new(slice.image_position_mm()?)
                + col * (dx * half_cols)
                + row * (dy * half_rows);
            if !center.as_slice().iter().all(|v| v.is_finite()) {
                return None;
            }
            centers.push(center);
            pixel_spacing.push([dy, dx]);
        }
        // Orient the search coordinate along displayed indices, including reversed stacks.
        if centers
            .get(1)
            .is_some_and(|c| (*c - centers[0]).dot(&normal) < 0.0)
        {
            normal = -normal;
        }
        let distances: Vec<_> = centers
            .iter()
            .map(|c| (*c - centers[0]).dot(&normal))
            .collect();
        if !distances
            .windows(2)
            .all(|p| p[1].is_finite() && p[1] > p[0])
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
                    s.slice_thickness
                        .map(|v| v.in_unit::<aequitas::systems::si::units::Millimeter>() / 2.0)
                        .filter(|v| v.is_finite() && *v > 0.0)
                })
                .collect(),
            pixel_spacing,
            anchor: None,
            centers,
            distances,
        };
        if let Some(sources) = &meta.slice_sources {
            stack.apply_reconstruction(sources, volume.spacing[0])?;
        }
        Some(stack)
    }

    pub(crate) fn corresponding_slice(&self, index: usize, target: &Self) -> Option<usize> {
        if !self.can_link(target) {
            return None;
        }
        let position = (*self.centers.get(index)? - target.centers[0]).dot(&target.normal);
        target.nearest(position)
    }

    pub(crate) fn can_link(&self, target: &Self) -> bool {
        self.distances.len() > 1
            && target.distances.len() > 1
            && self.study == target.study
            && self.frame == target.frame
            && self.within_angle(target, AUTOMATIC_ANGLE)
    }

    fn within_angle(&self, target: &Self, radians: f64) -> bool {
        self.normal
            .cross(&target.normal)
            .norm()
            .atan2(self.normal.dot(&target.normal).abs())
            <= radians
    }

    pub(crate) fn can_anchor(&self, target: &Self) -> bool {
        self.distances.len() > 1
            && target.distances.len() > 1
            && self.within_angle(target, 30.0_f64.to_radians())
    }

    /// Reader-chosen slices establish corresponding origins. Transfer signed
    /// travel along the stack normals in millimetres. The sign accounts for
    /// reversed acquisitions. This rule works in either direction and requires
    /// no common patient-space origin or inferred inter-study registration.
    pub(crate) fn anchored_slice(&self, index: usize, target: &Self) -> Option<usize> {
        if !self.can_anchor(target) {
            return None;
        }
        let travel = self.distances.get(index)? - self.distances.get(self.anchor?)?;
        let direction = self.normal.dot(&target.normal).signum();
        target.nearest(target.distances.get(target.anchor?)? + direction * travel)
    }

    /// Each slice owns the interval between adjacent midplanes. At equal
    /// distance the lower displayed index wins. Do not extrapolate beyond
    /// the outer half gap at either end of the acquisition.
    fn nearest(&self, position: f64) -> Option<usize> {
        let distances = &self.distances;
        let last = distances.len() - 1;
        if !position.is_finite()
            || position < -distances[1] / 2.0
            || position - distances[last] > (distances[last] - distances[last - 1]) / 2.0
        {
            return None;
        }
        Some(self.closest(position))
    }

    fn closest(&self, position: f64) -> usize {
        let distances = &self.distances;
        let upper = distances.partition_point(|&d| d < position);
        if upper == 0 {
            return 0;
        }
        if upper == distances.len()
            || position - distances[upper - 1] <= distances[upper] - position
        {
            upper - 1
        } else {
            upper
        }
    }
}

pub(crate) mod cursor;
mod reference;
mod reformat;
pub(crate) use reference::PlaneTrace;

#[cfg(test)]
mod tests;
