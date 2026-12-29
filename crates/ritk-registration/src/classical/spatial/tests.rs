use super::transform::transform_point;
use super::*;
use crate::types::AffineTransform;
use leto::Array2;

#[test]
fn test_kabsch_identity() {
    let fixed = Array2::from_vec([3, 3], vec![0., 0., 0., 1., 0., 0., 0., 1., 0.])
        .expect("valid dimension");
    let (rotation, translation) =
        landmark_fit(&fixed, &fixed).expect("infallible: validated precondition");

    assert_eq!(translation, [0.0; 3]);
    let expected = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    for (r, e) in rotation.iter().zip(expected.iter()) {
        assert!((r - e).abs() < 1e-10, "rotation[i]={r} expected {e}");
    }
}

#[test]
fn test_build_homogeneous_matrix() {
    let rotation = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
    let translation = [1., 2., 3.];
    let matrix = build_homogeneous_matrix(&rotation, &translation);

    assert_eq!(matrix.0[3], 1.);
    assert_eq!(matrix.0[7], 2.);
    assert_eq!(matrix.0[11], 3.);
    assert_eq!(matrix.0[15], 1.);
}

#[test]
fn test_transform_point() {
    let point = [1., 0., 0.];
    let transform = AffineTransform([
        1., 0., 0., 10., 0., 1., 0., 20., 0., 0., 1., 30., 0., 0., 0., 1.,
    ]);
    let result = transform_point(&point, &transform);

    assert!((result[0] - 11.).abs() < 1e-10);
    assert!((result[1] - 20.).abs() < 1e-10);
    assert!((result[2] - 30.).abs() < 1e-10);
}

#[test]
fn extract_spatial_transform_requires_proper_orthogonality() {
    let angle = 0.7_f64;
    let pure_rotation = AffineTransform([
        angle.cos(),
        -angle.sin(),
        0.0,
        2.0,
        angle.sin(),
        angle.cos(),
        0.0,
        -3.0,
        0.0,
        0.0,
        1.0,
        4.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]);
    assert!(matches!(
        extract_spatial_transform(&pure_rotation).expect("valid"),
        SpatialTransform::RigidBody { .. }
    ));

    // Row norms stay near 1.0 (sqrt(1 + 0.08^2) ≈ 1.0032 < 1.01), but rows are non-orthogonal.
    let small_shear = AffineTransform([
        1.0, 0.08, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    assert!(matches!(
        extract_spatial_transform(&small_shear).expect("valid"),
        SpatialTransform::Affine { .. }
    ));

    // Unit-norm orthogonal rows with det = -1 (reflection).
    let reflection = AffineTransform([
        -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    assert!(matches!(
        extract_spatial_transform(&reflection).expect("valid"),
        SpatialTransform::Affine { .. }
    ));

    // Rank-1 matrix whose rows all have norm 1.0.
    let rank_one = AffineTransform([
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    assert!(matches!(
        extract_spatial_transform(&rank_one).expect("valid"),
        SpatialTransform::Affine { .. }
    ));
}

#[test]
fn affine_perturbations_span_all_twelve_dof() {
    let perturbations = generate_affine_perturbations();
    assert_eq!(perturbations.len(), 24);
    for axis in 0..12 {
        assert!(perturbations[axis * 2][axis] > 0.0);
        assert_eq!(
            perturbations[axis * 2][axis],
            -perturbations[axis * 2 + 1][axis]
        );
    }

    let sheared = apply_affine_perturbation(
        &AffineTransform::IDENTITY,
        &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, -0.2, 0.3],
    );
    assert!((sheared.0[1] - 0.1).abs() < 1e-12);
    assert!((sheared.0[2] - (-0.2)).abs() < 1e-12);
    assert!((sheared.0[6] - 0.3).abs() < 1e-12);
}

#[test]
fn landmark_direction_and_fre_are_in_input_units() {
    let moving =
        Array2::from_vec([3, 3], vec![0., 0., 0., 1., 0., 0., 0., 2., 0.]).expect("moving");
    let fixed = Array2::from_vec([3, 3], vec![4., 5., 6., 4., 6., 6., 2., 5., 6.]).expect("fixed");
    let (r, t) = landmark_fit(&fixed, &moving).expect("fit");
    assert!((r[1] + 1.).abs() < 1e-13);
    assert!(compute_fre(&fixed, &moving, &r, &t) < 1e-13);
    let shifted = [t[0] + 3., t[1] + 4., t[2]];
    assert!((compute_fre(&fixed, &moving, &r, &shifted) - 5.).abs() < 1e-13);
    let short = Array2::from_vec([2, 3], vec![0.; 6]).expect("short");
    assert!(landmark_fit(&short, &short).is_err());
}
