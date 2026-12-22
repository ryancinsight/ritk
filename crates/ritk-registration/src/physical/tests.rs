use super::{estimate, resample, ScalarGrid};
use crate::AffineTransform;
use anyhow::Result;
use std::sync::atomic::AtomicBool;

struct Grid([usize; 3]);

impl ScalarGrid for Grid {
    fn shape(&self) -> [usize; 3] {
        self.0
    }

    fn data(&self) -> &[f32] {
        &[1., 2., 3., 4., 5., 6., 7., 8.]
    }

    fn modality(&self) -> Option<&str> {
        Some("CT")
    }

    fn voxel_to_patient(&self, index: [f64; 3]) -> [f64; 3] {
        index
    }

    fn patient_to_voxel(&self, point: [f64; 3]) -> [f64; 3] {
        point
    }

    fn sample(&self, [z, y, x]: [f64; 3], linear: bool) -> Result<Option<f32>> {
        assert!(linear);
        if x > 1. {
            return Ok(None);
        }
        Ok(Some(
            self.data()[4 * z as usize + 2 * y as usize + x as usize],
        ))
    }

    fn has_padding(&self) -> bool {
        true
    }

    fn is_padding(&self, index: usize) -> bool {
        index == 3
    }
}

#[test]
fn pull_direction_and_padding_are_in_fixed_order() -> Result<()> {
    let grid = Grid([2; 3]);
    let mut pose = AffineTransform::IDENTITY;
    pose.0[11] = 1.;
    let mut mask = Vec::new();
    let pixels = resample(&grid, &grid, &pose, &AtomicBool::new(false), |i| {
        mask.push(i);
        Ok(())
    })?;
    assert_eq!(pixels, [2., -1024., 4., -1024., 6., -1024., 8., -1024.]);
    assert_eq!(mask, [1, 2, 3, 5, 7]);
    Ok(())
}

#[test]
fn invalid_shapes_and_cancellation_stop_before_sampling() {
    let grid = Grid([2; 3]);
    let pose = AffineTransform::IDENTITY;
    let active = AtomicBool::new(false);
    let cancelled = AtomicBool::new(true);
    assert!(estimate(&Grid([1, 2, 4]), &grid, true, &active).is_err());
    assert!(resample(&Grid([3; 3]), &grid, &pose, &active, |_| panic!()).is_err());
    assert!(resample(&grid, &grid, &pose, &cancelled, |_| panic!()).is_err());
}
