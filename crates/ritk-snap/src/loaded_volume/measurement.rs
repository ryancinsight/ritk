//! Qualify physical measurements against the selected source geometry.
use super::{
    AcquiredPlanes, Length, LoadedVolume, Millimeter, READER_NONUNIFORM_SPACING_THRESHOLD,
    READER_ORIENTATION_DIRECTION_TOLERANCE,
};
use crate::geometry::{length_mm, PixelSpacing};
use ritk_spatial::Vector;

impl LoadedVolume {
    /// Rectified CT display and registration must refer to the exact grid
    /// produced by the decoder. Original IPPs include the discarded shear.
    pub(crate) fn matches_rectified_grid(&self) -> bool {
        let Some(meta) = self.metadata.as_deref() else {
            return false;
        };
        let [depth, rows, cols] = self.shape;
        meta.modality.as_deref() == Some("CT")
            && meta.dimensions == [rows, cols, depth]
            && meta.origin_mm() == self.origin
            && meta.spacing_mm() == self.spacing
            && ritk_spatial::Direction::<3>::from_column_major(meta.direction).to_row_major()
                == self.direction
            && self.measurement_pixel_spacing().is_some()
            && meta.slices.iter().all(|s| {
                s.image_position_patient.is_some() && s.image_orientation_patient.is_some()
            })
    }

    pub(crate) fn selected_mr_stack(&self) -> Option<&ritk_io::format::dicom::MrStack> {
        let metadata = self.metadata.as_deref()?;
        if metadata.enhanced_pet_selection.is_some() {
            return None;
        }
        metadata.slices.first()?.mr_stack.as_deref()
    }

    /// A member of a concatenation is not a spatial slice. Check the exact
    /// decoded allocation and affine before borrowing the selected frame proof.
    /// The voxel origin is in patient XYZ, while the shape and pitch are ZYX.
    fn selected_pet_grid(&self, selection: &ritk_io::EnhancedPetSelection) -> bool {
        let Some(selected) = selection.volumes().get(selection.selected_index()) else {
            return false;
        };
        self.channels == 1
            && std::sync::Arc::ptr_eq(&self.data, &selected.data)
            && self.shape == selected.shape
            && self.spacing == selected.spacing.to_array()
            && self.origin == selected.origin.to_array()
            && self.direction == selected.direction.to_row_major()
            && selection.selected_has_patient_geometry()
    }

    /// Returns source-qualified DICOM in-plane spacing for measurement admission.
    ///
    /// Every retained DICOM slice must supply the same PixelSpacing; absence or
    /// conflict returns `None` instead of using display fallback geometry.
    /// Non-DICOM volumes use their format geometry.
    pub(crate) fn measurement_pixel_spacing(&self) -> Option<PixelSpacing> {
        if self.acquired_planes == AcquiredPlanes::MosaicPreview {
            return None;
        }
        if let Some(group) = self.selected_mr_stack() {
            return group.spacing_valid.then(|| PixelSpacing {
                row: Length::from_unit::<Millimeter>(self.spacing[1]),
                column: Length::from_unit::<Millimeter>(self.spacing[2]),
            });
        }
        let Some(metadata) = self.metadata.as_deref() else {
            return Some(PixelSpacing {
                row: Length::from_unit::<Millimeter>(self.spacing[1]),
                column: Length::from_unit::<Millimeter>(self.spacing[2]),
            });
        };
        if let Some(selection) = &metadata.enhanced_pet_selection {
            return self.selected_pet_grid(selection).then(|| PixelSpacing {
                row: Length::from_unit::<Millimeter>(self.spacing[1]),
                column: Length::from_unit::<Millimeter>(self.spacing[2]),
            });
        }
        let mut slices = metadata.slices.iter();
        let [row, column] = slices.next()?.pixel_spacing?;
        slices
            .all(|slice| slice.pixel_spacing == Some([row, column]))
            .then_some(PixelSpacing { row, column })
    }

    pub(crate) fn measurement_spacing(&self) -> Option<(PixelSpacing, Option<Length>)> {
        let slice = self
            .metadata
            .is_none()
            .then_some(Length::from_unit::<Millimeter>(self.spacing[0]))
            .or_else(|| self.measurement_slice_spacing());
        Some((self.measurement_pixel_spacing()?, slice))
    }

    /// Returns the source-qualified distance between adjacent slice centres.
    ///
    /// Slice bases and step directions follow the reader's 1e-3 Euclidean
    /// direction-admission policy. This inherited approximation limit is not a
    /// floating-point error bound. Projected gaps use the reader's median and 1%
    /// maximum-relative-deviation policy; display spacing is never a fallback.
    pub(crate) fn measurement_slice_spacing(&self) -> Option<Length> {
        let metadata = self.metadata.as_deref()?;
        if let Some(group) = self.selected_mr_stack() {
            return group
                .depth_valid
                .then(|| Length::from_unit::<Millimeter>(self.spacing[0]));
        }
        if let Some(selection) = &metadata.enhanced_pet_selection {
            return (self.shape[0] > 1 && self.selected_pet_grid(selection))
                .then(|| Length::from_unit::<Millimeter>(self.spacing[0]));
        }
        if self.acquired_planes == AcquiredPlanes::Mosaic {
            return Some(Length::from_unit::<Millimeter>(self.spacing[0]));
        }
        let basis = |orientation: [f64; 6]| {
            let column =
                Vector::new([orientation[0], orientation[1], orientation[2]]).normalized()?;
            let row = Vector::new([orientation[3], orientation[4], orientation[5]]).normalized()?;
            Some((column, row, column.cross(&row).normalized()?))
        };
        let (column, row, normal) = basis(metadata.slices.first()?.image_orientation_patient?)?;
        let positions = metadata
            .slices
            .iter()
            .map(|slice| {
                let (candidate_column, candidate_row, _) = basis(slice.image_orientation_patient?)?;
                let position = Vector::new(slice.image_position_patient?.map(length_mm));
                ((candidate_column - column).norm() <= READER_ORIENTATION_DIRECTION_TOLERANCE
                    && (candidate_row - row).norm() <= READER_ORIENTATION_DIRECTION_TOLERANCE)
                    .then_some(position)
            })
            .collect::<Option<Vec<_>>>()?;
        let mut distances = positions
            .windows(2)
            .map(|pair| {
                let step = pair[1] - pair[0];
                let projection = normal.dot(&step);
                let expected = if projection.is_sign_negative() {
                    -normal
                } else {
                    normal
                };
                ((step.normalized()? - expected).norm() <= READER_ORIENTATION_DIRECTION_TOLERANCE)
                    .then_some(projection.abs())
            })
            .collect::<Option<Vec<_>>>()?;
        distances.sort_by(f64::total_cmp);
        let middle = distances.len() / 2;
        let (lower, upper) = distances.split_at(middle);
        let spacing = if distances.len().is_multiple_of(2) {
            lower.last()?.midpoint(*upper.first()?)
        } else {
            *upper.first()?
        };
        (spacing.is_finite()
            && spacing > 0.0
            && distances.iter().all(|distance| {
                ((distance - spacing) / spacing).abs() <= READER_NONUNIFORM_SPACING_THRESHOLD
            }))
        .then_some(Length::from_unit::<Millimeter>(spacing))
    }
}
