//! Validation and sampling helpers for physical-plane reslicing.

use super::{ResliceError, ResliceInterpolation};
use crate::geometry::affine::AffineTransform;
use crate::LoadedVolume;

const MAX_OUTPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_OUTPUT_SAMPLES: usize = MAX_OUTPUT_BYTES / std::mem::size_of::<f32>();
const MAX_SOURCE_SAMPLES: usize = 256 * 1024 * 1024;
const COORDINATE_TOLERANCE_FACTOR: f64 = 128.0;

pub(crate) fn validate_volume(volume: &LoadedVolume) -> Result<AffineTransform, ResliceError> {
    if volume.channels == 0 || volume.shape.contains(&0) {
        return Err(ResliceError::EmptyVolume);
    }
    if volume.channels != 1 {
        return Err(ResliceError::UnsupportedChannels {
            channels: volume.channels,
        });
    }
    let expected = volume
        .shape
        .iter()
        .try_fold(usize::from(volume.channels), |count, extent| {
            count.checked_mul(*extent)
        })
        .ok_or(ResliceError::SampleCountOverflow {
            shape: volume.shape,
            channels: volume.channels,
        })?;
    if volume.data.len() != expected {
        return Err(ResliceError::MalformedPayload {
            expected,
            actual: volume.data.len(),
        });
    }
    AffineTransform::from_parts(volume.origin, volume.direction, volume.spacing)
        .map_err(|source| ResliceError::InvalidGeometry { source })
}

pub(super) fn validate_plane_vectors(
    origin: [f64; 3],
    horizontal: [f64; 3],
    vertical: [f64; 3],
    depth: [f64; 3],
) -> Result<(), ResliceError> {
    if !origin
        .into_iter()
        .chain(horizontal)
        .chain(vertical)
        .chain(depth)
        .all(f64::is_finite)
    {
        return Err(ResliceError::InvalidPlaneBasis);
    }
    if vector_norm(horizontal) == 0.0 || vector_norm(vertical) == 0.0 {
        return Err(ResliceError::InvalidPlaneBasis);
    }
    let cross = cross_product(horizontal, vertical);
    let scale = vector_norm(horizontal) * vector_norm(vertical);
    if vector_norm(cross) <= COORDINATE_TOLERANCE_FACTOR * f64::EPSILON.sqrt() * scale {
        return Err(ResliceError::InvalidPlaneBasis);
    }
    Ok(())
}

pub(super) fn validate_dimensions(
    dimensions: [usize; 2],
    depth_samples: usize,
) -> Result<(), ResliceError> {
    if dimensions.contains(&0) || depth_samples == 0 {
        return Err(ResliceError::EmptyRequest);
    }
    let output_samples = dimensions[0]
        .checked_mul(dimensions[1])
        .ok_or(ResliceError::OutputTooLarge { dimensions })?;
    if output_samples > MAX_OUTPUT_SAMPLES {
        return Err(ResliceError::OutputTooLarge { dimensions });
    }
    let source_samples = output_samples
        .checked_mul(depth_samples)
        .ok_or(ResliceError::WorkTooLarge)?;
    if source_samples > MAX_SOURCE_SAMPLES {
        return Err(ResliceError::WorkTooLarge);
    }
    Ok(())
}

pub(super) fn validate_volume_bounds(
    origin: [f64; 3],
    steps: [[f64; 3]; 3],
    dimensions: [usize; 2],
    depth_samples: usize,
    shape: [usize; 3],
) -> Result<(), ResliceError> {
    let max_offsets = [
        dimensions[0].saturating_sub(1) as f64,
        dimensions[1].saturating_sub(1) as f64,
        depth_samples.saturating_sub(1) as f64,
    ];
    for horizontal in [0.0, max_offsets[0]] {
        for vertical in [0.0, max_offsets[1]] {
            for depth in [0.0, max_offsets[2]] {
                let coordinate = add_scaled(
                    add_scaled(add_scaled(origin, steps[0], horizontal), steps[1], vertical),
                    steps[2],
                    depth,
                );
                validate_coordinate(coordinate, shape)?;
            }
        }
    }
    Ok(())
}

fn validate_coordinate(coordinate: [f64; 3], shape: [usize; 3]) -> Result<(), ResliceError> {
    for (value, extent) in coordinate.into_iter().zip(shape) {
        let maximum = extent.saturating_sub(1) as f64;
        let tolerance = COORDINATE_TOLERANCE_FACTOR * f64::EPSILON * maximum.abs().max(1.0);
        if !value.is_finite() || value < -tolerance || value > maximum + tolerance {
            return Err(ResliceError::OutOfVolume { coordinate });
        }
    }
    Ok(())
}

pub(crate) fn sample_volume(
    volume: &LoadedVolume,
    coordinate: [f64; 3],
    interpolation: ResliceInterpolation,
) -> Result<f32, ResliceError> {
    match interpolation {
        ResliceInterpolation::Nearest => {
            let (_, value) = sample_nearest_voxel(volume, coordinate)?;
            Ok(value)
        }
        ResliceInterpolation::Linear => {
            validate_coordinate(coordinate, volume.shape)?;
            sample_trilinear(volume, clamp_coordinate(coordinate, volume.shape))
        }
    }
}

/// Return the exact sampled voxel together with its value so callers can
/// check stored padding without rounding the physical coordinate a second time.
pub(crate) fn sample_nearest_voxel(
    volume: &LoadedVolume,
    coordinate: [f64; 3],
) -> Result<([usize; 3], f32), ResliceError> {
    validate_coordinate(coordinate, volume.shape)?;
    let index = clamp_coordinate(coordinate, volume.shape).map(|value| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "validated voxel coordinate is finite and within usize extent"
        )]
        {
            value.round() as usize
        }
    });
    Ok((index, volume.pixel_at(index[0], index[1], index[2])))
}

fn sample_trilinear(volume: &LoadedVolume, coordinate: [f64; 3]) -> Result<f32, ResliceError> {
    let lower = coordinate.map(f64::floor);
    let upper = [
        lower[0].min(volume.shape[0].saturating_sub(1) as f64),
        lower[1].min(volume.shape[1].saturating_sub(1) as f64),
        lower[2].min(volume.shape[2].saturating_sub(1) as f64),
    ];
    let upper_index = upper.map(|value| {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "validated voxel coordinate is finite and within usize extent"
        )]
        {
            value as usize
        }
    });
    let next = [
        (upper_index[0] + 1).min(volume.shape[0].saturating_sub(1)),
        (upper_index[1] + 1).min(volume.shape[1].saturating_sub(1)),
        (upper_index[2] + 1).min(volume.shape[2].saturating_sub(1)),
    ];
    let weights = [
        (coordinate[0] - upper[0]) as f32,
        (coordinate[1] - upper[1]) as f32,
        (coordinate[2] - upper[2]) as f32,
    ];
    let x00 = lerp(
        volume.pixel_at(upper_index[0], upper_index[1], upper_index[2]),
        volume.pixel_at(next[0], upper_index[1], upper_index[2]),
        weights[0],
    );
    let x01 = lerp(
        volume.pixel_at(upper_index[0], upper_index[1], next[2]),
        volume.pixel_at(next[0], upper_index[1], next[2]),
        weights[0],
    );
    let x10 = lerp(
        volume.pixel_at(upper_index[0], next[1], upper_index[2]),
        volume.pixel_at(next[0], next[1], upper_index[2]),
        weights[0],
    );
    let x11 = lerp(
        volume.pixel_at(upper_index[0], next[1], next[2]),
        volume.pixel_at(next[0], next[1], next[2]),
        weights[0],
    );
    let y0 = lerp(x00, x10, weights[1]);
    let y1 = lerp(x01, x11, weights[1]);
    Ok(lerp(y0, y1, weights[2]))
}

fn lerp(first: f32, second: f32, weight: f32) -> f32 {
    first + (second - first) * weight
}

fn clamp_coordinate(coordinate: [f64; 3], shape: [usize; 3]) -> [f64; 3] {
    [
        coordinate[0].clamp(0.0, shape[0].saturating_sub(1) as f64),
        coordinate[1].clamp(0.0, shape[1].saturating_sub(1) as f64),
        coordinate[2].clamp(0.0, shape[2].saturating_sub(1) as f64),
    ]
}

pub(super) fn patient_step_to_voxel(
    transform: &AffineTransform,
    origin: [f64; 3],
    step: [f64; 3],
) -> [f64; 3] {
    let shifted = [
        origin[0] + step[0],
        origin[1] + step[1],
        origin[2] + step[2],
    ];
    let first = transform.patient_to_voxel(origin);
    let second = transform.patient_to_voxel(shifted);
    [
        second[0] - first[0],
        second[1] - first[1],
        second[2] - first[2],
    ]
}

pub(super) fn voxel_step(transform: &AffineTransform, base: [f64; 3], axis: usize) -> [f64; 3] {
    let first = transform.voxel_to_patient(base);
    let mut next = base;
    next[axis] += 1.0;
    let second = transform.voxel_to_patient(next);
    [
        second[0] - first[0],
        second[1] - first[1],
        second[2] - first[2],
    ]
}

pub(super) fn axis_index(index: usize, axis: usize) -> [f64; 3] {
    let mut coordinate = [0.0; 3];
    coordinate[axis] = index as f64;
    coordinate
}

pub(super) fn add_scaled(first: [f64; 3], second: [f64; 3], scale: f64) -> [f64; 3] {
    [
        first[0] + second[0] * scale,
        first[1] + second[1] * scale,
        first[2] + second[2] * scale,
    ]
}

pub(super) fn vector_norm(vector: [f64; 3]) -> f64 {
    vector
        .into_iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
}

pub(super) fn cross_product(first: [f64; 3], second: [f64; 3]) -> [f64; 3] {
    [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]
}

#[cfg(test)]
pub(crate) mod registered_nearest_qualification {
    use super::*;
    use crate::session::save_to_file;
    use crate::session::workspace::{open_registered_workspace, tests::fixture_with_shapes};

    // Frozen predecessor: sample with the clamped coordinate, then round the
    // original coordinate again to select the voxel for the padding check.
    pub(crate) fn predecessor(
        volume: &LoadedVolume,
        coordinate: [f64; 3],
    ) -> Result<([usize; 3], f32), ResliceError> {
        validate_coordinate(coordinate, volume.shape)?;
        let clamped = clamp_coordinate(coordinate, volume.shape);
        let index = clamped.map(f64::round).map(|value| value as usize);
        let value = volume.pixel_at(index[0], index[1], index[2]);
        Ok((coordinate.map(|v| v.round() as usize), value))
    }

    fn check_equivalence(volume: &LoadedVolume, coordinate: [f64; 3]) {
        match (
            predecessor(volume, coordinate),
            sample_nearest_voxel(volume, coordinate),
        ) {
            (Ok((old_index, old)), Ok((new_index, new))) => {
                assert_eq!(old_index, new_index, "{coordinate:?}");
                assert_eq!(old.to_bits(), new.to_bits(), "{coordinate:?}");
                assert_eq!(
                    volume.is_padding_at(old_index),
                    volume.is_padding_at(new_index)
                );
            }
            (Err(ResliceError::OutOfVolume { .. }), Err(ResliceError::OutOfVolume { .. })) => {}
            other => panic!("sampling mismatch at {coordinate:?}: {other:?}"),
        }
    }

    #[test]
    fn registered_secondary_nearest_boundaries() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("workspace.json");
        save_to_file(
            &fixture_with_shapes(&path, [3, 4, 5], [5, 6, 7], [40., -166., 25.])?,
            &path,
        )?;
        let workspace = open_registered_workspace(&path)?;
        let volume = &workspace.secondary()[0];
        for axis in 0..3 {
            let maximum = (volume.shape[axis] - 1) as f64;
            let epsilon = COORDINATE_TOLERANCE_FACTOR * f64::EPSILON * maximum.max(1.);
            for value in [
                f64::NEG_INFINITY,
                f64::NAN,
                -2. * epsilon,
                -epsilon / 2.,
                -0.,
                0.5 - f64::EPSILON,
                0.5,
                0.5 + f64::EPSILON,
                maximum,
                maximum + epsilon / 2.,
                maximum + 2. * epsilon,
                f64::INFINITY,
            ] {
                let mut coordinate = [1.; 3];
                coordinate[axis] = value;
                check_equivalence(volume, coordinate);
            }
        }
        for z in 0..volume.shape[0] {
            for y in 0..volume.shape[1] {
                for x in 0..volume.shape[2] {
                    check_equivalence(volume, [z as f64, y as f64, x as f64]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "explicit same-runner release comparison"]
    fn registered_secondary_nearest_release_comparison() -> anyhow::Result<()> {
        use std::{fmt::Write as _, hint::black_box, time::Instant};

        let root = tempfile::tempdir()?;
        let path = root.path().join("workspace.json");
        save_to_file(
            &fixture_with_shapes(&path, [16, 512, 512], [32, 129, 385], [40., -166., 25.])?,
            &path,
        )?;
        let workspace = open_registered_workspace(&path)?;
        let volume = &workspace.secondary()[0];
        let mut report = String::from("case,coordinates,baseline_ns,candidate_ns\n");
        for (name, outside) in [("in-volume", false), ("mixed", true)] {
            let coordinates: Vec<_> = (0..512)
                .flat_map(|row| {
                    (0..512).map(move |col| {
                        let y = if outside && col % 4 == 0 {
                            -1.
                        } else {
                            f64::from(row) * 128. / 511.
                        };
                        [15., y, f64::from(col) * 384. / 511.]
                    })
                })
                .collect();
            for &coordinate in &coordinates {
                check_equivalence(volume, coordinate);
            }
            let mut baseline = [0; 9];
            let mut candidate = [0; 9];
            for i in 0..9 {
                for optimized in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    for &coordinate in &coordinates {
                        let sample = if optimized {
                            sample_nearest_voxel(volume, black_box(coordinate))
                        } else {
                            predecessor(volume, black_box(coordinate))
                        };
                        let _ = black_box(sample);
                    }
                    let elapsed = start.elapsed().as_nanos();
                    if optimized {
                        candidate[i] = elapsed;
                    } else {
                        baseline[i] = elapsed;
                    }
                }
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            writeln!(
                report,
                "{name},{},{},{}",
                coordinates.len(),
                baseline[4],
                candidate[4]
            )?;
        }
        std::fs::write(std::env::var("RITK_SECONDARY_NEAREST_COMPARISON")?, report)?;
        Ok(())
    }
}
