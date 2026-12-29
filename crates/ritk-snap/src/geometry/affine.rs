//! Validated Cartesian voxel and patient-coordinate transforms.

use thiserror::Error;

/// Failure while constructing a physical-space affine transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AffineError {
    /// The origin contains a non-finite coordinate.
    #[error("physical origin contains a non-finite coordinate")]
    NonFiniteOrigin,
    /// The direction matrix contains a non-finite coordinate.
    #[error("direction matrix contains a non-finite coordinate")]
    NonFiniteDirection,
    /// At least one voxel spacing is not positive and finite.
    #[error("voxel spacing must be positive and finite")]
    InvalidSpacing,
    /// The scaled direction matrix cannot be inverted safely.
    #[error("direction and spacing form a singular affine")]
    Singular,
}

/// A validated affine map between continuous voxel and patient coordinates.
///
/// The voxel axes use the viewer's `[depth, row, column]` order. `direction`
/// is row-major and its columns are those three physical axis directions;
/// `spacing` is `[dz, dy, dx]` in millimetres. The forward map is
/// `origin + direction * diag(spacing) * voxel`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineTransform {
    origin: [f64; 3],
    voxel_to_patient: [f64; 9],
    patient_to_voxel: [f64; 9],
}

impl AffineTransform {
    /// Construct and validate an affine transform from image metadata.
    ///
    /// # Errors
    /// Returns [`AffineError`] when metadata is non-finite, has non-positive
    /// spacing, or cannot be inverted.
    pub fn from_parts(
        origin: [f64; 3],
        direction: [f64; 9],
        spacing: [f64; 3],
    ) -> Result<Self, AffineError> {
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(AffineError::NonFiniteOrigin);
        }
        if !direction.iter().all(|value| value.is_finite()) {
            return Err(AffineError::NonFiniteDirection);
        }
        if !spacing
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
        {
            return Err(AffineError::InvalidSpacing);
        }

        let voxel_to_patient = [
            direction[0] * spacing[0],
            direction[1] * spacing[1],
            direction[2] * spacing[2],
            direction[3] * spacing[0],
            direction[4] * spacing[1],
            direction[5] * spacing[2],
            direction[6] * spacing[0],
            direction[7] * spacing[1],
            direction[8] * spacing[2],
        ];
        let patient_to_voxel = invert3x3(voxel_to_patient).ok_or(AffineError::Singular)?;
        Ok(Self {
            origin,
            voxel_to_patient,
            patient_to_voxel,
        })
    }

    /// A translation changes neither linear part nor its inverse.
    pub(crate) fn with_origin(&self, origin: [f64; 3]) -> Result<Self, AffineError> {
        if !origin.iter().all(|value| value.is_finite()) {
            return Err(AffineError::NonFiniteOrigin);
        }
        Ok(Self { origin, ..*self })
    }

    /// Map a continuous voxel coordinate to patient coordinates.
    #[must_use]
    pub fn voxel_to_patient(&self, voxel: [f64; 3]) -> [f64; 3] {
        [
            self.origin[0]
                + self.voxel_to_patient[0] * voxel[0]
                + self.voxel_to_patient[1] * voxel[1]
                + self.voxel_to_patient[2] * voxel[2],
            self.origin[1]
                + self.voxel_to_patient[3] * voxel[0]
                + self.voxel_to_patient[4] * voxel[1]
                + self.voxel_to_patient[5] * voxel[2],
            self.origin[2]
                + self.voxel_to_patient[6] * voxel[0]
                + self.voxel_to_patient[7] * voxel[1]
                + self.voxel_to_patient[8] * voxel[2],
        ]
    }

    /// Map a patient coordinate to a continuous voxel coordinate.
    #[must_use]
    pub fn patient_to_voxel(&self, patient: [f64; 3]) -> [f64; 3] {
        let centered = [
            patient[0] - self.origin[0],
            patient[1] - self.origin[1],
            patient[2] - self.origin[2],
        ];
        [
            self.patient_to_voxel[0] * centered[0]
                + self.patient_to_voxel[1] * centered[1]
                + self.patient_to_voxel[2] * centered[2],
            self.patient_to_voxel[3] * centered[0]
                + self.patient_to_voxel[4] * centered[1]
                + self.patient_to_voxel[5] * centered[2],
            self.patient_to_voxel[6] * centered[0]
                + self.patient_to_voxel[7] * centered[1]
                + self.patient_to_voxel[8] * centered[2],
        ]
    }

    /// Return a unit vector for one voxel axis in patient space.
    #[must_use]
    pub fn axis_direction(&self, axis: usize) -> Option<[f64; 3]> {
        if axis > 2 {
            return None;
        }
        let vector = [
            self.voxel_to_patient[axis],
            self.voxel_to_patient[3 + axis],
            self.voxel_to_patient[6 + axis],
        ];
        let norm = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        (norm.is_finite() && norm > 0.0).then_some([
            vector[0] / norm,
            vector[1] / norm,
            vector[2] / norm,
        ])
    }
}

fn invert3x3(matrix: [f64; 9]) -> Option<[f64; 9]> {
    let determinant = matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7])
        - matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6])
        + matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
    let scale = matrix
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let threshold = 128.0 * f64::EPSILON * scale * scale * scale;
    if !determinant.is_finite()
        || !scale.is_finite()
        || scale == 0.0
        || determinant.abs() <= threshold
    {
        return None;
    }
    let inverse_determinant = 1.0 / determinant;
    Some([
        (matrix[4] * matrix[8] - matrix[5] * matrix[7]) * inverse_determinant,
        (matrix[2] * matrix[7] - matrix[1] * matrix[8]) * inverse_determinant,
        (matrix[1] * matrix[5] - matrix[2] * matrix[4]) * inverse_determinant,
        (matrix[5] * matrix[6] - matrix[3] * matrix[8]) * inverse_determinant,
        (matrix[0] * matrix[8] - matrix[2] * matrix[6]) * inverse_determinant,
        (matrix[2] * matrix[3] - matrix[0] * matrix[5]) * inverse_determinant,
        (matrix[3] * matrix[7] - matrix[4] * matrix[6]) * inverse_determinant,
        (matrix[1] * matrix[6] - matrix[0] * matrix[7]) * inverse_determinant,
        (matrix[0] * matrix[4] - matrix[1] * matrix[3]) * inverse_determinant,
    ])
}

/// Reorder a `LoadedVolume::direction` (row-major, columns in tensor order
/// `[depth, row, col]`) into the `[x(col), y(row), z(slice)]` column order
/// that the ritk-io RT-STRUCT and DICOM-SEG converters expect (#1240).
///
/// Row `i` keeps its patient axis; columns 0 and 2 swap, so
/// `out[3i + j] = direction[3i + 2 - j]`.
#[must_use]
pub fn direction_xyz_columns(direction: [f64; 9]) -> [f64; 9] {
    std::array::from_fn(|k| {
        let (row, column) = (k / 3, k % 3);
        direction[3 * row + 2 - column]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropic_rotated_round_trip_preserves_patient_point() {
        let transform = AffineTransform::from_parts(
            [10.0, 20.0, 30.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [2.0, 3.0, 0.5],
        )
        .expect("valid transform");
        let voxel = [4.0, 5.0, 6.0];
        let patient = transform.voxel_to_patient(voxel);
        let recovered = transform.patient_to_voxel(patient);
        for (actual, expected) in recovered.into_iter().zip(voxel) {
            assert!((actual - expected).abs() <= 32.0 * f64::EPSILON);
        }
    }

    #[test]
    fn invalid_spacing_and_singular_direction_are_rejected() {
        assert_eq!(
            AffineTransform::from_parts([0.0; 3], [1.0; 9], [1.0, 0.0, 1.0]),
            Err(AffineError::InvalidSpacing)
        );
        assert_eq!(
            AffineTransform::from_parts([0.0; 3], [0.0; 9], [1.0; 3]),
            Err(AffineError::Singular)
        );
    }

    /// Axial CT as loaded by RITK: depth→z, row→y, col→x (anti-diagonal).
    const AXIAL: [f64; 9] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];

    fn axial_label_map() -> ritk_annotation::LabelImage {
        let mut table = ritk_annotation::LabelTable::new();
        table
            .add_label(1, "Lesion", ritk_annotation::RgbaBytes::new(255, 0, 0, 255))
            .expect("label");
        let mut map = ritk_annotation::LabelImage::new([3, 8, 8], table);
        for r in 2..6 {
            for c in 1..7 {
                map.set_label_at([1, r, c], 1);
            }
        }
        map
    }

    #[test]
    fn direction_xyz_columns_reverses_tensor_columns() {
        assert_eq!(
            direction_xyz_columns(AXIAL),
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        );
    }

    /// #1240: exported RT-STRUCT contours of an axial slice lie on that
    /// slice's patient plane z = origin_z + k·dz, inside the image's x range.
    #[test]
    fn rt_struct_export_of_axial_volume_stays_on_slice_plane() {
        let (origin, spacing) = ([-180.0, -180.0, -300.0], [2.5, 0.7, 0.7]);
        let rt = ritk_io::label_map_to_rt_struct(
            &axial_label_map(),
            origin,
            spacing,
            direction_xyz_columns(AXIAL),
        )
        .expect("rt struct");
        let transform = AffineTransform::from_parts(origin, AXIAL, spacing).expect("affine");
        let plane_z = transform.voxel_to_patient([1.0, 0.0, 0.0])[2];
        let points: Vec<[f64; 3]> = rt
            .rois
            .iter()
            .flat_map(|roi| roi.contours.iter())
            .flat_map(|contour| contour.points.iter().copied())
            .collect();
        assert!(!points.is_empty());
        for point in points {
            assert!((point[2] - plane_z).abs() < 1e-9, "point {point:?}");
            assert!(point[0] >= origin[0] && point[0] <= origin[0] + 8.0 * 0.7);
        }
    }

    /// #1240: the DICOM-SEG of an axial volume is axial (IOP 1,0,0,0,1,0)
    /// and its frames step along patient z.
    #[test]
    fn dicom_seg_export_of_axial_volume_has_axial_orientation() {
        let (origin, spacing) = ([-180.0, -180.0, -300.0], [2.5, 0.7, 0.7]);
        let seg = ritk_io::label_map_to_dicom_seg(
            &axial_label_map(),
            origin,
            spacing,
            direction_xyz_columns(AXIAL),
            ritk_io::SegEncoding::Binary,
        )
        .expect("seg");
        assert_eq!(seg.image_orientation, Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]));
        let transform = AffineTransform::from_parts(origin, AXIAL, spacing).expect("affine");
        for position in seg.image_position_per_frame.iter().flatten() {
            let k = ((position[2] - origin[2]) / spacing[0]).round();
            let expected = transform.voxel_to_patient([k, 0.0, 0.0]);
            for axis in 0..3 {
                assert!(
                    (position[axis] - expected[axis]).abs() < 1e-9,
                    "{position:?}"
                );
            }
        }
        assert!(!seg.image_position_per_frame.is_empty());
    }
}
