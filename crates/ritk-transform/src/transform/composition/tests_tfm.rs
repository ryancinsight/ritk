//! Unit tests for ITK `.tfm` v1.0 reader and writer (#1606).

use super::{CompositeTransform, TfmError, TransformDescription};
use tempfile::tempdir;

#[test]
fn round_trip_translation_and_affine_3d() {
    let composite = CompositeTransform {
        dimensionality: 3,
        description: String::new(),
        transforms: vec![
            TransformDescription::Translation {
                offset: vec![1.5, -2.0, 3.25],
            },
            TransformDescription::Affine {
                matrix: vec![
                    1.0, 0.1, 0.0, 10.0, //
                    0.0, 1.0, -0.2, -5.0, //
                    0.0, 0.0, 1.0, 2.5, //
                    0.0, 0.0, 0.0, 1.0,
                ],
            },
        ],
    };

    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("composite.tfm");
    composite.write_tfm(&path).expect("write_tfm");
    let loaded = CompositeTransform::read_tfm(&path).expect("read_tfm");

    assert_eq!(loaded.dimensionality, 3);
    assert_eq!(loaded.transforms, composite.transforms);
}

#[test]
fn folds_nonzero_fixed_parameters_center() {
    // 90° rotation around z about center c = (10, 0, 0), t = (0, 0, 0):
    // x' = A(x - c) + c => t_eff = c - A*c = (10, -10, 0).
    let tfm = "\
#Insight Transform File V1.0
#Transform 0
Transform: AffineTransform_double_3_3
Parameters: 0 -1 0 1 0 0 0 0 1 0 0 0
FixedParameters: 10 0 0
";
    let parsed = CompositeTransform::from_tfm_str(tfm).expect("parse");
    let TransformDescription::Affine { matrix } = &parsed.transforms[0] else {
        panic!("expected affine");
    };
    assert!((matrix[3] - 10.0).abs() < 1e-12);
    assert!((matrix[7] + 10.0).abs() < 1e-12);
    assert!((matrix[11]).abs() < 1e-12);
}

#[test]
fn parses_float_identity_and_2d_affine() {
    let tfm = "\
#Insight Transform File V1.0
#Transform 0
Transform: IdentityTransform_float_2_2
Parameters:
FixedParameters:
#Transform 1
Transform: AffineTransform_float_2_2
Parameters: 2 0 0 3 4 5
FixedParameters: 0 0
";
    let parsed = CompositeTransform::from_tfm_str(tfm).expect("parse");
    assert_eq!(parsed.dimensionality, 2);
    assert_eq!(parsed.transforms.len(), 2);
    assert_eq!(
        parsed.transforms[0],
        TransformDescription::Translation {
            offset: vec![0.0, 0.0]
        }
    );
    assert_eq!(
        parsed.transforms[1],
        TransformDescription::Affine {
            matrix: vec![2.0, 0.0, 4.0, 0.0, 3.0, 5.0, 0.0, 0.0, 1.0]
        }
    );
}

#[test]
fn rejects_invalid_header_dim_mismatch_and_non_finite() {
    assert!(matches!(
        CompositeTransform::from_tfm_str("Transform: AffineTransform_double_3_3\n"),
        Err(TfmError::InvalidHeader)
    ));
    let mixed = "\
#Insight Transform File V1.0
#Transform 0
Transform: TranslationTransform_double_3_3
Parameters: 1 2 3
#Transform 1
Transform: TranslationTransform_double_2_2
Parameters: 1 2
";
    assert!(matches!(
        CompositeTransform::from_tfm_str(mixed),
        Err(TfmError::DimensionalityMismatch { .. })
    ));
    let nan = "\
#Insight Transform File V1.0
#Transform 0
Transform: TranslationTransform_double_3_3
Parameters: 1 NaN 3
";
    assert!(matches!(
        CompositeTransform::from_tfm_str(nan),
        Err(TfmError::NonFinite { .. })
    ));
}

#[test]
fn displacement_field_text_round_trip() {
    let composite = CompositeTransform {
        dimensionality: 3,
        description: String::new(),
        transforms: vec![TransformDescription::DisplacementField {
            dims: vec![1, 1, 1],
            origin: vec![0.0; 3],
            spacing: vec![1.0; 3],
            components: vec![vec![0.0]; 3],
        }],
    };
    let text = composite.to_tfm_string().expect("field export");
    assert_eq!(
        CompositeTransform::from_tfm_str(&text).expect("field import"),
        composite
    );
}
