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

struct PaddedGrid {
    values: Vec<f32>,
    padded_columns: usize,
}

impl ScalarGrid for PaddedGrid {
    fn shape(&self) -> [usize; 3] {
        [8; 3]
    }

    fn data(&self) -> &[f32] {
        &self.values
    }

    fn modality(&self) -> Option<&str> {
        Some("MR")
    }

    fn voxel_to_patient(&self, index: [f64; 3]) -> [f64; 3] {
        index
    }

    fn patient_to_voxel(&self, point: [f64; 3]) -> [f64; 3] {
        point
    }

    fn sample(&self, point: [f64; 3], linear: bool) -> Result<Option<f32>> {
        let [z, y, x] = point;
        assert!(x >= self.padded_columns as f64, "padding reached sampler");
        let offset = 64 * z as usize + 8 * y as usize;
        let a = self.values[offset + x as usize];
        if !linear {
            return Ok(Some(a));
        }
        let b = self.values[offset + x.ceil() as usize];
        Ok(Some(a + (b - a) * x.fract() as f32))
    }

    fn has_padding(&self) -> bool {
        self.padded_columns != 0
    }

    fn is_padding(&self, index: usize) -> bool {
        index % 8 < self.padded_columns
    }
}

#[test]
fn stored_padding_never_enters_physical_fit_or_fractional_support() -> Result<()> {
    use super::metric::{Input, Samples, Stage};
    let make = |fill: f32, padded_columns: usize| PaddedGrid {
        values: (0usize..512)
            .map(|i| {
                if i % 8 < padded_columns {
                    fill
                } else {
                    ((i * 37) % 101) as f32
                }
            })
            .collect(),
        padded_columns,
    };
    assert!(Input::new(&make(0.0, 8)).is_err());
    let fixed = make(f32::NAN, 1);
    let moving = make(-10_000., 1);
    let fixed = Input::new(&fixed)?;
    let moving = Input::new(&moving)?;
    assert_eq!(fixed.center, moving.center);
    let mut pose = AffineTransform::IDENTITY;
    let mut samples = Samples::new(&fixed, &moving, pose, Stage::Capture)?;
    let active = AtomicBool::new(false);
    let initial = samples.score(&moving, &pose, &active)?;
    assert!(initial > 0.0);
    // An x=1 sample now needs the padded x=0 neighbour. The domain must
    // drop it before calling the adapter and restore it on the next pose.
    pose.0[11] = -0.25;
    assert!(samples.score(&moving, &pose, &active)?.is_finite());
    assert_eq!(
        samples.score(&moving, &AffineTransform::IDENTITY, &active)?,
        initial
    );
    Ok(())
}
