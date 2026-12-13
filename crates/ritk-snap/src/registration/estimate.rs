//! Estimate a rigid pose between two scalar images.
use super::metric::{Input, Samples, Stage};
use super::volume::center;
use crate::geometry::affine::AffineTransform as Grid;
use crate::LoadedVolume;
use anyhow::{ensure, Result};
use ritk_registration::{search_rigid_pose, AffineTransform, RigidSearchAnchor, RigidSearchConfig};
use std::sync::atomic::AtomicBool;

pub(crate) fn estimate(
    fixed: &LoadedVolume,
    moving: &LoadedVolume,
    fixed_grid: Grid,
    moving_grid: Grid,
    shared_frame: bool,
    cancelled: &AtomicBool,
) -> Result<AffineTransform> {
    // Partial-volume histogramming interpolates only the moving signal.
    // Canonicalize CT/MR sampling so reversing the requested output grid
    // inverts the same rigid transform instead of changing the objective.
    let inverse =
        moving.modality.as_deref() == Some("CT") && fixed.modality.as_deref() == Some("MR");
    let (fixed, moving, fixed_grid, moving_grid) = if inverse {
        (moving, fixed, moving_grid, fixed_grid)
    } else {
        (fixed, moving, fixed_grid, moving_grid)
    };
    let fixed = Input::new(fixed, fixed_grid)?;
    let moving = Input::new(moving, moving_grid)?;
    let mut anchor = if shared_frame {
        RigidSearchAnchor::try_new(AffineTransform::IDENTITY, fixed.center)?
    } else {
        RigidSearchAnchor::from_centers(fixed.center, moving.center)?
    };
    let mut capture = Samples::new(&fixed, &moving, anchor.transform(), Stage::Capture)?;
    let mut score = |pose: &AffineTransform| capture.score(&moving, pose, cancelled);
    if !shared_frame {
        let centered = RigidSearchAnchor::from_centers(
            center(fixed.volume, fixed.grid),
            center(moving.volume, moving.grid),
        )?;
        if score(&centered.transform())? >= score(&anchor.transform())? {
            anchor = centered;
        }
        // A change of FrameOfReferenceUID alone does not imply a displacement.
        // Admit identity only when its measured overlap and NMI improve the fit.
        if score(&AffineTransform::IDENTITY)? > score(&anchor.transform())? {
            anchor = RigidSearchAnchor::try_new(AffineTransform::IDENTITY, fixed.center)?;
        }
    }

    if !shared_frame
        && fixed.volume.modality.as_deref() == Some("CT")
        && moving.volume.modality.as_deref() == Some("MR")
    {
        // Separate tilt from cranio-caudal displacement. Sweep the nearest
        // quadrant at the coarse capture resolution about the LPS left axis.
        // Compare all starts on the same samples before local optimization.
        let mut best = score(&anchor.transform())?;
        for seed in [
            RigidSearchAnchor::from_centers(fixed.center, moving.center)?,
            RigidSearchAnchor::from_centers(
                center(fixed.volume, fixed.grid),
                center(moving.volume, moving.grid),
            )?,
        ] {
            for step in -11..=11 {
                let (sin, cos) = (f64::from(step) * 4.).to_radians().sin_cos();
                let [a, b, c] = seed.fixed_center_mm();
                let [x, y, z] = seed.moving_center_mm();
                for dy in -4..=4 {
                    for dz in -4..=4 {
                        let candidate = AffineTransform([
                            1.,
                            0.,
                            0.,
                            x - a,
                            0.,
                            cos,
                            -sin,
                            y - b * cos + c * sin + f64::from(dy) * 6.,
                            0.,
                            sin,
                            cos,
                            z - b * sin - c * cos + f64::from(dz) * 6.,
                            0.,
                            0.,
                            0.,
                            1.,
                        ]);
                        let value = score(&candidate)?;
                        if value > best {
                            best = value;
                            anchor = RigidSearchAnchor::try_new(candidate, seed.fixed_center_mm())?;
                        }
                    }
                }
            }
        }
    }
    // Fix the fine sampling domains at the captured pose, leaving a margin for
    // small residual rotations. Symmetric scoring reduces interpolation bias.
    let mut refinement = None;
    let refine = |pose: &AffineTransform| {
        let inverse = inverse_rigid(pose);
        let (forward, backward) = match &mut refinement {
            Some(domains) => domains,
            None => {
                let prepare = || -> Result<_> {
                    Ok((
                        Samples::new(&fixed, &moving, *pose, Stage::Refinement)?,
                        Samples::new(&moving, &fixed, inverse, Stage::Refinement)?,
                    ))
                };
                refinement.insert(prepare().map_err(|error| {
                    ritk_registration::classical::RegistrationError::InvalidInput(error.to_string())
                })?)
            }
        };
        Ok((forward.score(&moving, pose, cancelled)?
            + backward.score(&fixed, &inverse, cancelled)?)
            * 0.5)
    };
    let fit = search_rigid_pose(
        anchor,
        RigidSearchConfig::try_new(20.0, 32.0, 0.5, 0.75, 96)?.with_structural_half_range_cells(
            std::num::NonZeroU8::new(5).expect("positive cell count"),
        ),
        score,
        refine,
    )?;
    ensure!(
        !fit.capture_saturated,
        "The rigid fit reached its search limit. Check the selected anatomy and field of view."
    );
    ensure!(
        fit.structural_score > 0.0,
        "No usable intensity correspondence was found."
    );
    Ok(if inverse {
        inverse_rigid(&fit.structural_transform)
    } else {
        fit.structural_transform
    })
}

fn inverse_rigid(pose: &AffineTransform) -> AffineTransform {
    let matrix = pose.as_array();
    let mut inverse = AffineTransform::IDENTITY;
    for row in 0..3 {
        for column in 0..3 {
            inverse.0[row * 4 + column] = matrix[column * 4 + row];
        }
        inverse.0[row * 4 + 3] = -(0..3)
            .map(|k| matrix[k * 4 + row] * matrix[k * 4 + 3])
            .sum::<f64>();
    }
    inverse
}
