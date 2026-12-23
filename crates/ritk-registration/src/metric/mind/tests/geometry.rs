use anyhow::Result;
use eunomia::convert::IntegerTarget;
use eunomia::FloatElement;
use ritk_spatial::{Direction, Point, Spacing};

use super::{identity_image, image, synthetic_values};
use crate::metric::mind::geometry::{sample_for_test, trilinear_background, CartesianGeometry};
use crate::types::AffineTransform;

#[test]
fn native_sampling_matches_independent_classical_physical_oracle() -> Result<()> {
    let shape = [9, 10, 11];
    let values = synthetic_values(shape);
    let fixed_origin = [12.0, -7.0, 30.0];
    let fixed_spacing = [1.25, 2.0, 3.5];
    let fixed_direction = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let moving_origin = [-5.0, 9.0, 4.0];
    let moving_spacing = [0.75, 1.5, 2.25];
    let moving_direction = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let fixed = image(
        vec![0.0; shape.into_iter().product()],
        shape,
        Point::new(fixed_origin),
        Spacing::new(fixed_spacing),
        Direction::from_rows(fixed_direction),
    )?;
    let moving = image(
        values.clone(),
        shape,
        Point::new(moving_origin),
        Spacing::new(moving_spacing),
        Direction::from_rows(moving_direction),
    )?;
    let transform = AffineTransform::new([
        0.0, -1.0, 0.0, 3.0, 1.0, 0.0, 0.0, -2.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let fixed_index = [4, 5, 6];
    let actual = sample_for_test(&moving, &fixed, &transform, fixed_index)?;
    let expected = classical_sample_oracle(
        &values,
        shape,
        fixed_index,
        fixed_origin,
        fixed_spacing,
        fixed_direction,
        moving_origin,
        moving_spacing,
        moving_direction,
        transform.as_array(),
    );
    let bound = 128.0 * f32::EPSILON * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= bound,
        "actual={actual}, expected={expected}, bound={bound}"
    );
    Ok(())
}

/// Regression for #1192: MIND's fixed index -> world -> moving index map must
/// be the canonical ritk-image map, checked against `Image`'s own transforms
/// (independent of MIND's matrices) with anisotropic spacing and a
/// non-identity direction, so any axis reversal changes the numbers.
#[test]
fn cartesian_geometry_matches_canonical_image_transforms() -> Result<()> {
    let shape = [5, 6, 7];
    let image = image(
        vec![0.0; shape.into_iter().product()],
        shape,
        Point::new([3.0, -1.5, 8.0]),
        Spacing::new([4.0, 1.0, 0.5]),
        Direction::from_rows([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    )?;
    let geometry = CartesianGeometry::try_from_image(&image, "fixed")?;
    let index = [2_usize, 3, 4];
    let world = geometry.index_to_world(index)?;
    let expected = image
        .continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new([2.0, 3.0, 4.0]));
    for axis in 0..3 {
        assert!(
            (f64::from(world[axis]) - expected[axis]).abs() < 1e-5,
            "index_to_world axis {axis}: {} vs canonical {}",
            world[axis],
            expected[axis]
        );
    }

    // World -> index: the batch map returns innermost-first columns.
    let probe = [world[0] + 0.75, world[1] - 0.5, world[2] + 2.0];
    let recovered = geometry.world_to_index(probe)?;
    let batch =
        coeus_tensor::Tensor::<f32, coeus_core::SequentialBackend>::from_slice([1, 3], &probe)?;
    let canonical = image.world_to_index_native(&batch)?;
    let canonical = canonical.as_slice();
    for axis in 0..3 {
        assert!(
            (recovered[axis] - canonical[2 - axis]).abs() < 1e-4,
            "world_to_index axis {axis}: {} vs canonical {}",
            recovered[axis],
            canonical[2 - axis]
        );
    }

    // The issue's scenario: 4 mm vs 2 mm slices, identity transform. Fixed
    // slice 10 must land on moving slice 20 with x and y unchanged.
    let direction = Direction::from_rows([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]);
    let fixed = image_with_spacing([4.0, 1.0, 1.0], direction)?;
    let moving = image_with_spacing([2.0, 1.0, 1.0], direction)?;
    let fixed = CartesianGeometry::try_from_image(&fixed, "fixed")?;
    let moving = CartesianGeometry::try_from_image(&moving, "moving")?;
    let moved = moving.world_to_index(fixed.index_to_world([10, 32, 32])?)?;
    assert_eq!(moved, [20.0, 32.0, 32.0]);
    Ok(())
}

fn image_with_spacing(spacing: [f64; 3], direction: Direction<3>) -> Result<super::TestImage> {
    let shape = [40, 64, 64];
    image(
        vec![0.0; shape.into_iter().product()],
        shape,
        Point::origin(),
        Spacing::new(spacing),
        direction,
    )
}

#[test]
fn scalar_sampler_matches_native_half_voxel_boundaries() -> Result<()> {
    let shape = [2; 3];
    let values = (1_u8..=8).map(f32::from).collect::<Vec<_>>();
    let moving = identity_image(values.clone(), shape)?;
    for (coordinate, expected) in [
        (-0.500_1_f32, 0.0),
        (-0.5, 1.0),
        (-0.25, 1.0),
        (1.25, 8.0),
        (1.499_9, 8.0),
        (1.5, 0.0),
    ] {
        let point = [coordinate; 3];
        let scalar = trilinear_background(&values, shape, point)?;
        let native = ritk_filter::resample::native::sample_moving_at_world(&moving, &point)?;
        assert_eq!(scalar, expected, "scalar sample at {coordinate}");
        assert_eq!(native, [expected], "native sample at {coordinate}");
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "independent test oracle exposes both physical frames"
)]
fn classical_sample_oracle(
    values: &[f32],
    shape: [usize; 3],
    fixed_index: [usize; 3],
    fixed_origin: [f64; 3],
    fixed_spacing: [f64; 3],
    fixed_direction: [[f64; 3]; 3],
    moving_origin: [f64; 3],
    moving_spacing: [f64; 3],
    moving_direction: [[f64; 3]; 3],
    transform: &[f64; 16],
) -> f32 {
    // ritk-image metadata is in tensor-axis order: spacing[a] and direction
    // column a belong to data index axis a (#1192).
    let fixed_metadata_index =
        fixed_index.map(|v| f64::from(u32::try_from(v).expect("test index fits u32")));
    let fixed_world = mat_vec_add(
        fixed_direction,
        std::array::from_fn(|axis| fixed_metadata_index[axis] * fixed_spacing[axis]),
        fixed_origin,
    );
    let classical = [fixed_world[2], fixed_world[1], fixed_world[0]];
    let moved_classical: [f64; 3] = std::array::from_fn(|row| {
        transform[row * 4] * classical[0]
            + transform[row * 4 + 1] * classical[1]
            + transform[row * 4 + 2] * classical[2]
            + transform[row * 4 + 3]
    });
    let moved_world = [moved_classical[2], moved_classical[1], moved_classical[0]];
    let relative = std::array::from_fn(|axis| moved_world[axis] - moving_origin[axis]);
    let inverse = transpose(moving_direction);
    let metadata_index = mat_vec(inverse, relative);
    let data_index: [f64; 3] =
        std::array::from_fn(|axis| metadata_index[axis] / moving_spacing[axis]);
    trilinear_oracle(values, shape, data_index)
}

fn mat_vec(matrix: [[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|row| {
        matrix[row][0] * vector[0] + matrix[row][1] * vector[1] + matrix[row][2] * vector[2]
    })
}

fn mat_vec_add(matrix: [[f64; 3]; 3], vector: [f64; 3], add: [f64; 3]) -> [f64; 3] {
    let product = mat_vec(matrix, vector);
    std::array::from_fn(|axis| product[axis] + add[axis])
}

fn transpose(matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| std::array::from_fn(|column| matrix[column][row]))
}

fn trilinear_oracle(values: &[f32], shape: [usize; 3], point: [f64; 3]) -> f32 {
    if (0..3).any(|axis| {
        let extent = f64::from(u32::try_from(shape[axis]).expect("test extent fits u32"));
        point[axis] < -0.5 || point[axis] >= extent - 0.5
    }) {
        return 0.0;
    }
    let point: [f64; 3] = std::array::from_fn(|axis| {
        let extent = f64::from(u32::try_from(shape[axis]).expect("test extent fits u32"));
        point[axis].clamp(0.0, extent - 1.0)
    });
    let lower = point.map(usize::from_truncated);
    let upper: [usize; 3] = std::array::from_fn(|axis| (lower[axis] + 1).min(shape[axis] - 1));
    let fraction: [f64; 3] = std::array::from_fn(|axis| {
        point[axis] - f64::from(u32::try_from(lower[axis]).expect("test index fits u32"))
    });
    let mut result = 0.0_f64;
    for high_z in [false, true] {
        for high_y in [false, true] {
            for high_x in [false, true] {
                let high = [high_z, high_y, high_x];
                let index: [usize; 3] =
                    std::array::from_fn(|axis| if high[axis] { upper[axis] } else { lower[axis] });
                let weight = (0..3)
                    .map(|axis| {
                        if high[axis] {
                            fraction[axis]
                        } else {
                            1.0 - fraction[axis]
                        }
                    })
                    .product::<f64>();
                let linear = index[0] * shape[1] * shape[2] + index[1] * shape[2] + index[2];
                result += f64::from(values[linear]) * weight;
            }
        }
    }
    f32::from_f64(result)
}
