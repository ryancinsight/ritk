//! Pull moving intensities onto the fixed grid without copying source data.
use super::{validate, ScalarGrid};
use crate::classical::spatial::transform_point;
use crate::AffineTransform;
use anyhow::{ensure, Context, Result};
use std::sync::atomic::{AtomicBool, Ordering};

/// Return samples in fixed-grid order. Report outside and padded indices
/// through the sink so callers can retain their own compact mask format.
pub fn resample(
    fixed: &impl ScalarGrid,
    moving: &impl ScalarGrid,
    transform: &AffineTransform,
    cancelled: &AtomicBool,
    mut mark_padding: impl FnMut(usize) -> Result<()>,
) -> Result<Vec<f32>> {
    validate(fixed)?;
    validate(moving)?;
    let outside = if moving.modality() == Some("CT") {
        -1024.0
    } else {
        0.0
    };
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(fixed.data().len())
        .context("allocate registered volume")?;
    let mut overlap = false;
    for z in 0..fixed.shape()[0] {
        ensure!(
            !cancelled.load(Ordering::Relaxed),
            "Registration cancelled."
        );
        for y in 0..fixed.shape()[1] {
            for x in 0..fixed.shape()[2] {
                let point = fixed.voxel_to_patient([z as f64, y as f64, x as f64]);
                let source = moving.patient_to_voxel(transform_point(&point, transform));
                let value = match moving.sample(source, true)? {
                    Some(v) => {
                        if touches_padding(moving, source) {
                            mark_padding(pixels.len())?;
                        } else {
                            overlap = true;
                        }
                        v
                    }
                    None => {
                        mark_padding(pixels.len())?;
                        outside
                    }
                };
                pixels.push(value);
            }
        }
    }
    ensure!(
        overlap,
        "transformed volumes have no overlapping voxel centres"
    );
    Ok(pixels)
}

// Valid trilinear support includes only nonzero-weight neighbours.
// At integer coordinates the floor and ceil coincide.
pub(super) fn touches_padding(volume: &impl ScalarGrid, source: [f64; 3]) -> bool {
    if !volume.has_padding() {
        return false;
    }
    let [depth, rows, cols] = volume.shape();
    let support = |v: f64, n: usize| {
        let v = v.clamp(0., (n - 1) as f64);
        (v.floor() as usize)..=(v.ceil() as usize)
    };
    support(source[0], depth).any(|z| {
        support(source[1], rows)
            .any(|y| support(source[2], cols).any(|x| volume.is_padding((z * rows + y) * cols + x)))
    })
}
