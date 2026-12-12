//! Grid agreement in patient space, with an independent voxel-space bound.
use crate::{geometry::affine::AffineTransform, LoadedVolume};
use anyhow::{ensure, Result};

pub(super) struct Grid<'a> {
    pub volume: &'a LoadedVolume,
    pub affine: AffineTransform,
}

impl<'a> Grid<'a> {
    pub fn new(volume: &'a LoadedVolume) -> Result<Self> {
        ensure!(!volume.shape.contains(&0), "empty image geometry");
        let affine = AffineTransform::from_parts(volume.origin, volume.direction, volume.spacing)?;
        Ok(Self { volume, affine })
    }

    /// Two rounded binary32 factors (direction and spacing) and a rounded
    /// product give a relative error bounded by (1+u)^3 - 1 < 4u with
    /// u = EPSILON/2. Comparing two such encodings costs at most 8u.
    /// This also bounds a direction cosine near zero in its unit vector.
    /// Test the step independently so singleton axes cannot hide a flip.
    pub fn axis(&self, axis: usize, direction: [f64; 3], spacing: f64) -> Result<()> {
        let target = self.volume;
        ensure!(
            spacing > 0.0 && spacing.is_finite(),
            "invalid geometry spacing"
        );
        for (row, cosine) in direction.into_iter().enumerate() {
            let step = target.spacing[axis];
            let expected = step * target.direction[3 * row + axis];
            ensure!(
                (spacing * cosine - expected).abs() <= relative_bound() * step,
                "segmentation geometry mismatch on axis {axis}"
            );
        }
        Ok(())
    }

    /// An affine difference attains every component extremum at a corner.
    /// Comparing all corners therefore covers every interior voxel. Scale
    /// the patient-space bound by the absolute terms before cancellation.
    /// Even at a large origin the inverse must select the very same voxel.
    pub fn point(&self, voxel: [f64; 3], patient: [f64; 3]) -> Result<()> {
        let target = self.volume;
        let expected = self.affine.voxel_to_patient(voxel);
        let located = self.affine.patient_to_voxel(patient);
        for i in 0..3 {
            let magnitude = voxel
                .iter()
                .enumerate()
                .fold(target.origin[i].abs(), |acc, (axis, index)| {
                    acc + target.spacing[axis] * index.abs()
                });
            ensure!(
                magnitude.is_finite()
                    && (expected[i] - patient[i]).abs() <= relative_bound() * magnitude
                    && (located[i] - voxel[i]).abs() < 0.5,
                "segmentation geometry mismatch at voxel {voxel:?}"
            );
        }
        Ok(())
    }

    pub fn extent(&self, axis: usize) -> Result<f64> {
        // File dimensions fit u32. Every such integer is exact in binary64.
        Ok(f64::from(u32::try_from(self.volume.shape[axis] - 1)?))
    }
}

fn relative_bound() -> f64 {
    4.0 * f64::from(f32::EPSILON)
}
