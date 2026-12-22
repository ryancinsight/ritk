//! File-axes affines and the nearest signed axis relabeling.

use super::*;
use crate::{file_axes_direction, SignedAxisPermutation};

fn metadata(origin: [f64; 3], spacing: [f64; 3], direction: Direction<3>) -> ImageMetadata<3> {
    ImageMetadata::new(Point::new(origin), Spacing::new(spacing), direction)
}

#[test]
fn file_axes_geometry_is_a_diagonal_affine_in_file_order() -> Result<()> {
    // Tensor spacing [sz, sy, sx] = [4, 2, 0.5] puts sx first in the affine.
    let geometry = metadata([-0.4, -10.3, 5.25], [4.0, 2.0, 0.5], file_axes_direction());
    let affine = file_axes_affine(&geometry);
    assert_eq!(
        affine,
        [
            [0.5, 0.0, 0.0, -0.4],
            [0.0, 2.0, 0.0, -10.3],
            [0.0, 0.0, 4.0, 5.25],
        ]
    );
    assert_eq!(metadata_from_file_axes_affine(&affine)?, geometry);
    Ok(())
}

#[test]
fn an_oblique_scaled_affine_splits_into_unit_columns_and_norms() -> Result<()> {
    // File X steps (0.6, 0.8, 0) · 5; file Y steps (-0.8, 0.6, 0) · 10.
    let affine = [
        [3.0, -8.0, 0.0, 1.0],
        [4.0, 6.0, 0.0, 2.0],
        [0.0, 0.0, -2.0, 3.0],
    ];
    let geometry = metadata_from_file_axes_affine(&affine)?;
    assert_eq!(geometry.spacing().to_array(), [2.0, 10.0, 5.0]);
    assert_eq!(geometry.origin().to_array(), [1.0, 2.0, 3.0]);
    assert_eq!(
        *geometry.direction(),
        Direction::from_rows([[0.0, -0.8, 0.6], [0.0, 0.6, 0.8], [-1.0, 0.0, 0.0]])
    );
    assert_eq!(file_axes_affine(&geometry), affine);
    Ok(())
}

#[test]
fn degenerate_affines_are_errors() {
    let mut zero_column = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    zero_column[1][1] = 0.0;
    assert!(metadata_from_file_axes_affine(&zero_column).is_err());
    let mut not_finite = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    not_finite[2][3] = f64::NAN;
    let error = metadata_from_file_axes_affine(&not_finite).expect_err("NaN origin");
    assert!(error.to_string().contains("[2, 3]"), "{error}");
    // File X and file Y step the same way: every column has a length, but
    // the direction cannot be inverted.
    let dependent = [
        [-2.0, -2.0, 0.0, 6.0],
        [0.0, 0.0, 4.0, -6.0],
        [0.0, 0.0, 0.0, -16.0],
    ];
    let error = metadata_from_file_axes_affine(&dependent).expect_err("dependent columns");
    assert!(error.to_string().contains("singular"), "{error}");
}

#[test]
fn nearest_relabeling_of_an_exact_permutation_is_between() {
    let to = file_axes_direction();
    for from in [
        Direction::identity(),
        Direction::from_rows([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]),
        to,
    ] {
        let nearest = SignedAxisPermutation::nearest(&from, &to).expect("valid directions");
        assert_eq!(Some(nearest), SignedAxisPermutation::between(&from, &to));
        assert_eq!(nearest.reexpress_direction(&from), to);
    }
}

#[test]
fn nearest_relabeling_keeps_an_oblique_direction_oblique() {
    // Identity rotated 30 degrees about world Z: tensor axis 0 still runs
    // nearest +X, so it becomes file X (output axis 2), and so on.
    let (sin, cos) = 30_f64.to_radians().sin_cos();
    let from = Direction::from_rows([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]);
    let to = file_axes_direction();
    let nearest = SignedAxisPermutation::nearest(&from, &to).expect("valid directions");
    assert_eq!(
        Some(nearest),
        SignedAxisPermutation::from_axes([2, 1, 0], [false; 3])
    );
    assert_eq!(
        nearest.reexpress_direction(&from),
        Direction::from_rows([[0.0, -sin, cos], [0.0, cos, sin], [1.0, 0.0, 0.0]])
    );
    assert_eq!(SignedAxisPermutation::nearest(&from, &from), None);
    assert_eq!(
        SignedAxisPermutation::nearest(&Direction::zeros(), &to),
        None
    );
}
