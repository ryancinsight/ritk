//! Transform-map and Transformix tests (acceptance item 2 of
//! ritk #1859): stored maps round-trip, and applying a map reproduces
//! the crate's own resampling paths.

use super::transform_map::bspline_section;
use super::{transformix, transformix_points, ParameterMap, TransformParameterMap};
use crate::bspline_ffd::warp_image_bspline;
use crate::bspline_ffd::VolumeDims;
use crate::classical::spatial::resample_linear;
use crate::types::AffineTransform;
use leto::Array3;

fn patterned_volume() -> Array3<f64> {
    Array3::from_vec(
        [6, 7, 8],
        (0..6 * 7 * 8)
            .map(|i| {
                let (z, y, x) = (i / 56, (i / 8) % 7, i % 8);
                (100 + 10 * z + 3 * y + x) as f64
            })
            .collect(),
    )
    .expect("shape matches")
}

#[test]
fn transform_map_text_round_trips() {
    let text = "\
(Transform \"AffineTransform\")
(TransformParameters 1 0 0 0 1 0 0 0 1 2 0 -1)
(CenterOfRotationPoint 3.5 3 2.5)

(Transform \"BSplineTransform\")
(TransformParameters 0 0 0 0)
(GridSize 2 1 1)
(GridSpacing 4 4 4)
(GridOrigin 0 0 0)
";
    let map = TransformParameterMap::parse(text).expect("parses");
    assert_eq!(map.sections.len(), 2);
    let reparsed = TransformParameterMap::parse(&map.to_elastix_string()).expect("reparses");
    assert_eq!(map, reparsed);
}

#[test]
fn affine_section_applies_the_centred_transform() {
    // T(x) = 2(x - c) + c + t with c = (1,1,1), t = (1,0,0).
    let map = TransformParameterMap::parse(
        "(Transform \"AffineTransform\")\n\
         (TransformParameters 2 0 0 0 2 0 0 0 2 1 0 0)\n\
         (CenterOfRotationPoint 1 1 1)\n",
    )
    .expect("parses");
    let out = transformix_points(&[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], &map).expect("applies");
    assert_eq!(out[0], [2.0, 1.0, 1.0], "the centre maps to c + t");
    assert_eq!(out[1], [4.0, 1.0, 1.0]);
}

#[test]
fn sections_compose_in_application_order() {
    // First translate by (1,0,0), then rotate 90 degrees about z:
    // (0,0,0) -> (1,0,0) -> (0,1,0).
    let text = "\
(Transform \"TranslationTransform\")
(TransformParameters 1 0 0)

(Transform \"EulerTransform\")
(TransformParameters 0 0 1.5707963267948966 0 0 0)
(CenterOfRotationPoint 0 0 0)
";
    let map = TransformParameterMap::parse(text).expect("parses");
    let out = transformix_points(&[[0.0, 0.0, 0.0]], &map).expect("applies");
    assert!(
        (out[0][0]).abs() < 1e-12 && (out[0][1] - 1.0).abs() < 1e-12 && out[0][2].abs() < 1e-12,
        "expected (0,1,0), got {:?}",
        out[0]
    );
}

#[test]
fn transformix_resample_matches_the_direct_resampler() {
    let moving = patterned_volume();
    let map = TransformParameterMap::parse(
        "(Transform \"TranslationTransform\")\n\
         (TransformParameters 1 0 -1)\n\
         (ResampleInterpolator \"FinalLinearInterpolator\")\n",
    )
    .expect("parses");
    let warped = transformix(&moving, &map).expect("applies");
    let direct = resample_linear(
        &moving,
        &Array3::zeros(moving.shape()),
        &AffineTransform::new([
            1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 1.0,
        ]),
    )
    .expect("resamples");
    assert_eq!(
        warped, direct,
        "the map path and the direct path are the same resample"
    );
}

#[test]
fn bspline_section_matches_the_ffd_warp_path() {
    let dims = [12usize, 12, 12];
    let moving: Vec<f32> = (0..dims[0] * dims[1] * dims[2])
        .map(|i| ((i * 37) % 101) as f32)
        .collect();
    let ctrl_dims = [6usize, 6, 6];
    let n = ctrl_dims[0] * ctrl_dims[1] * ctrl_dims[2];
    let cp = |phase: f64, amp: f64| -> Vec<f64> {
        (0..n)
            .map(|i| amp * (phase + 0.7 * i as f64).sin())
            .collect()
    };
    let (cp_x, cp_y, cp_z) = (cp(0.0, 0.30), cp(1.3, 0.20), cp(2.1, 0.10));
    let mut source = ParameterMap::new();
    source.set(
        "ResampleInterpolator",
        vec!["FinalLinearInterpolator".into()],
    );
    let section = bspline_section(
        [cp_x.clone(), cp_y.clone(), cp_z.clone()],
        [ctrl_dims[2], ctrl_dims[1], ctrl_dims[0]],
        [4.0, 4.0, 4.0],
        [0.0; 3],
        &source,
    );
    let map = TransformParameterMap::single(section);
    let volume = Array3::from_shape_vec(dims, moving.iter().map(|&v| f64::from(v)).collect())
        .expect("shape matches");
    let warped = transformix(&volume, &map).expect("applies");

    let f32_of = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let reference = warp_image_bspline(
        &moving,
        VolumeDims::new(dims),
        &f32_of(&cp_z),
        &f32_of(&cp_y),
        &f32_of(&cp_x),
        &ctrl_dims,
        &[4.0, 4.0, 4.0],
    );
    // Interior only: the FFD warp clamps at borders while transformix
    // zero-fills, so border voxels legitimately differ.
    for z in 3..9 {
        for y in 3..9 {
            for x in 3..9 {
                let flat = (z * dims[1] + y) * dims[2] + x;
                let diff = (warped.get([z, y, x]).copied().expect("in-bounds sample")
                    - f64::from(reference[flat]))
                .abs();
                assert!(diff < 1e-3, "voxel ({z},{y},{x}) differs by {diff}");
            }
        }
    }
}

#[test]
fn default_pixel_value_fills_unsupported_samples() {
    let moving = patterned_volume();
    for interpolator in [
        "FinalLinearInterpolator",
        "FinalNearestNeighborInterpolator",
    ] {
        let text = format!(
            "(Transform \"TranslationTransform\")\n\
             (TransformParameters 100 0 0)\n\
             (ResampleInterpolator \"{interpolator}\")\n\
             (DefaultPixelValue 7)\n"
        );
        let map = TransformParameterMap::parse(&text).expect("parses");
        let warped = transformix(&moving, &map).expect("applies");
        assert!(
            warped.iter().all(|&v| v == 7.0),
            "{interpolator}: every sample is unsupported and must take the default value"
        );
    }
}

#[test]
fn unsupported_resampling_and_chaining_are_refused_by_name() {
    let moving = patterned_volume();
    let bspline_resample = TransformParameterMap::parse(
        "(Transform \"TranslationTransform\")\n\
         (TransformParameters 1 0 0)\n\
         (ResampleInterpolator \"FinalBSplineInterpolator\")\n\
         (FinalBSplineInterpolationOrder 3)\n",
    )
    .expect("parses");
    let err = transformix(&moving, &bspline_resample)
        .expect_err("unsupported or malformed input must fail");
    assert!(err.to_string().contains("ResampleInterpolator"), "{err}");

    let chained = TransformParameterMap::parse(
        "(Transform \"TranslationTransform\")\n\
         (InitialTransformParametersFileName \"previous.txt\")\n\
         (TransformParameters 1 0 0)\n",
    )
    .expect("parses");
    let err = transformix(&moving, &chained).expect_err("unsupported or malformed input must fail");
    assert!(
        err.to_string()
            .contains("InitialTransformParametersFileName"),
        "{err}"
    );
}

#[test]
fn empty_map_is_the_identity() {
    let moving = patterned_volume();
    let warped = transformix(&moving, &TransformParameterMap::default()).expect("applies");
    assert_eq!(warped, moving);
}
