use super::{
    BinaryMinMaxCurvatureFlowConfig, BinaryMinMaxCurvatureFlowImageFilter,
    MinMaxCurvatureFlowConfig, MinMaxCurvatureFlowImageFilter,
};
use ritk_image::test_support as ts;
use ritk_tensor_ops::extract_vec;

type B = coeus_core::SequentialBackend;

// ── T-2: stencil_radius=0 guard ─────────────────────────────────────────────────

/// `stencil_radius = 0` is not a valid configuration: the directional
/// threshold functions divide by `r` (radius as f64), which would produce
/// Inf/NaN, and the sphere stencil degenerates to a single voxel, making
/// the gate meaningless.  The guard asserts `stencil_radius >= 1`.
#[test]
#[should_panic(expected = "stencil_radius must be >= 1")]
fn min_max_stencil_radius_zero_panics() {
    let img = ts::make_image::<f32, B, 3>(vec![1.0_f32; 16], [1, 4, 4]);
    let _out = MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig {
        num_iterations: 1,
        time_step: 0.05,
        stencil_radius: 0,
    })
    .apply(&img);
}

#[test]
fn binary_matches_sitk() {
    let (h, w) = (8usize, 8usize);
    let mut data = vec![0.0_f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let base = if (2..6).contains(&y) && (2..6).contains(&x) {
                1.0
            } else {
                -1.0
            };
            data[y * w + x] = base + 0.1 * ((x + y) % 3) as f32 - 0.1;
        }
    }
    let img = ts::make_image::<f32, B, 3>(data, [1, h, w]);
    let out = BinaryMinMaxCurvatureFlowImageFilter::new(BinaryMinMaxCurvatureFlowConfig {
        num_iterations: 3,
        time_step: 0.05,
        stencil_radius: 2,
        threshold: 0.0,
    })
    .apply(&img)
    .expect("infallible: validated precondition");
    let (got, _) = extract_vec(&out).expect("infallible: validated precondition");
    // ITK divides the step by R², so these come from sitk with a step of 0.05 · 2².
    let expect: [f32; 64] = [
        -1.1, -1.0, -0.93913, -1.1, -1.0, -0.93851, -1.1, -1.0, -1.0, -0.99486, -1.1, -1.00156,
        -0.94138, -1.1, -1.0, -0.93574, -0.93913, -1.1, 0.66208, 1.1, 0.92193, 0.66195, -0.93212,
        -1.1, -1.1, -1.00156, 1.1, 0.93575, 1.0, 1.1, -1.1, -1.01942, -1.0, -0.94138, 0.92193, 1.0,
        1.1, 0.91995, -1.00026, -0.93677, -0.93851, -1.1, 0.66195, 1.1, 0.91995, 0.66097, -0.94853,
        -1.1, -1.1, -1.0, -0.93212, -1.1, -1.00026, -0.94853, -1.13613, -1.02088, -1.0, -0.93574,
        -1.1, -1.01942, -0.93677, -1.1, -1.02088, -0.91514,
    ];
    for (i, (&g, &e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!(
            (g - e).abs() < 2e-3,
            "voxel {i}: ritk {g} vs sitk {e} (diff {})",
            (g - e).abs()
        );
    }
}

#[test]
fn matches_sitk_min_max_curvature_flow() {
    let (h, w) = (8usize, 8usize);
    let mut data = vec![0.0_f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let base = 10.0 * ((x * 3 + y * 7) % 5) as f32;
            let blob = if (2..6).contains(&y) && (2..6).contains(&x) {
                50.0
            } else {
                0.0
            };
            data[y * w + x] = base + blob;
        }
    }
    let img = ts::make_image::<f32, B, 3>(data, [1, h, w]);
    let out = MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig {
        num_iterations: 3,
        time_step: 0.05,
        stencil_radius: 2,
    })
    .apply(&img)
    .expect("infallible: validated precondition");
    let (got, _) = extract_vec(&out).expect("infallible: validated precondition");

    // ITK divides the step by R², so these come from sitk with a step of 0.05 · 2².
    let expect: [f32; 64] = [
        4.66758, 23.69102, 11.7104, 33.67897, 23.23657, 0.0, 30.0, 14.57666, 20.0, 6.61646,
        23.21385, 10.0, 35.01742, 19.45682, 0.0, 30.0, 40.0, 22.05882, 49.44315, 80.0, 60.0,
        76.25145, 19.45682, 0.0, 10.0, 34.30584, 63.55699, 50.0, 80.0, 60.0, 35.01742, 23.23657,
        24.15063, 10.0, 83.11298, 70.0, 50.0, 80.0, 10.0, 33.67897, 0.0, 22.84142, 57.59767,
        83.11298, 63.55699, 49.44315, 23.21385, 11.7104, 16.36298, 0.0, 22.84142, 10.0, 34.30584,
        22.05882, 6.61646, 23.69102, 36.90395, 16.36298, 0.0, 24.15063, 10.0, 40.0, 20.0, 4.66758,
    ];
    for (i, (&g, &e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!(
            (g - e).abs() < 2e-3,
            "voxel {i}: ritk {g} vs sitk {e} (diff {})",
            (g - e).abs()
        );
    }
}

/// The gate compares with samples across the gradient, so both axes must be
/// perpendicular to it in every octant and along every axis (#1246). ITK's
/// single-quadrant azimuth fails this for each gradient with `g_x < 0`.
#[test]
fn threshold_axes_are_perpendicular_to_every_gradient() {
    let dot = |a: [f64; 3], b: [f64; 3]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let steps = [-2.0, -0.5, 0.0, 0.25, 3.0];
    for gx in steps {
        for gy in steps {
            for gz in steps {
                let gradient = [gx, gy, gz];
                let Some([polar, azimuthal]) = super::perpendicular_axes(gx, gy, gz) else {
                    assert_eq!(gradient, [0.0; 3]);
                    continue;
                };
                for (a, b, expected) in [
                    (polar, gradient, 0.0),
                    (azimuthal, gradient, 0.0),
                    (polar, azimuthal, 0.0),
                    (polar, polar, 1.0),
                    (azimuthal, azimuthal, 1.0),
                ] {
                    assert!(
                        (dot(a, b) - expected).abs() < 1e-12,
                        "{gradient:?}: {a:?} · {b:?}"
                    );
                }
            }
        }
    }
}

/// Three iterations on a 4×5×6 volume at R = 2 against an independent NumPy
/// implementation. In ITK's released form that implementation matches
/// `sitk.MinMaxCurvatureFlow` to 2e-5 on a 12×14×16 volume for R of 1, 2 and 3.
/// `tests/test_min_max_curvature_flow.py` in ritk-python holds it.
#[test]
fn matches_the_reference_in_three_dimensions() {
    let data: Vec<f32> = (0..120)
        .map(|i| ((i * i * 7 + i * 13) % 29 * 3) as f32)
        .collect();
    let img = ts::make_image::<f32, B, 3>(data, [4, 5, 6]);
    let out = MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig {
        num_iterations: 3,
        time_step: 0.05,
        stencil_radius: 2,
    })
    .apply(&img)
    .expect("infallible: validated precondition");
    let (got, _) = extract_vec(&out).expect("infallible: validated precondition");
    let expect: [f32; 120] = [
        15.29906, 66.62775, 64.35451, 49.26581, 57.0, 24.93096, 37.97651, 69.55217, 23.02505, 51.0,
        54.0, 12.0, 23.74318, 52.11364, 42.58507, 15.2131, 74.84265, 26.39753, 36.0489, 49.33612,
        51.01435, 61.38513, 54.42197, 16.2312, 50.70213, 22.72699, 57.3595, 14.95931, 56.05725,
        12.75487, 66.98077, 75.0, 48.11053, 57.0, 26.10784, 29.24782, 84.0, 15.26103, 51.0,
        53.96706, 12.0, 14.95211, 53.66007, 44.9573, 31.94254, 76.16124, 31.8963, 30.7361, 48.9272,
        45.0, 62.78972, 58.82584, 18.59879, 45.11408, 28.39253, 46.09418, 6.0, 59.94706, 10.24494,
        50.64342, 64.24565, 50.01119, 57.0, 25.27148, 33.0, 62.74299, 30.26822, 51.0, 54.29588,
        12.0, 12.0, 50.07024, 47.99558, 24.70738, 76.19913, 32.31765, 33.22168, 44.67769, 49.14813,
        62.74072, 60.22182, 26.63869, 46.04175, 6.0, 56.50067, 6.0, 69.0, 0.0, 60.0, 65.56505,
        45.0, 57.0, 28.59292, 33.0, 63.12362, 24.97487, 45.98895, 54.0, 12.0, 16.19102, 54.0, 51.0,
        26.46788, 63.81011, 33.7583, 31.0718, 44.75332, 45.0, 57.39683, 64.93196, 8.85354,
        45.01608, 6.0, 53.09977, 27.36072, 62.40706, 6.78122, 50.17437, 65.55754, 45.0,
    ];
    for (i, (&g, &e)) in got.iter().zip(expect.iter()).enumerate() {
        assert!((g - e).abs() < 1e-4, "voxel {i}: ritk {g}, reference {e}");
    }
}

/// Both gated flows with their default step on fine voxels (#1215, #1246).
#[test]
fn fine_voxels_stay_within_the_range_of_the_input() {
    let dims = [10, 14, 14];
    // A deterministic noisy step along x.
    let input: Vec<f32> = (0..dims.iter().product::<usize>())
        .map(|i| {
            let level = if i % 14 < 7 { 100.0 } else { 200.0 };
            level + (i * 7919 % 61) as f32 - 30.0
        })
        .collect();
    let bounds = |values: &[f32]| {
        values.iter().fold((f32::MAX, f32::MIN), |(low, high), &v| {
            (low.min(v), high.max(v))
        })
    };
    let (low, high) = bounds(&input);
    let margin = 0.05 * (high - low);
    for spacing in [[0.3; 3], [0.5, 0.2, 0.2]] {
        let image = ts::make_image_with_spacing::<f32, B, 3>(input.clone(), dims, spacing);
        let plain = MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig::default());
        let binary = BinaryMinMaxCurvatureFlowImageFilter::new(BinaryMinMaxCurvatureFlowConfig {
            threshold: 150.0,
            ..Default::default()
        });
        for out in [plain.apply(&image), binary.apply(&image)] {
            let (values, _) = extract_vec(&out.expect("splittable step")).expect("host data");
            let (got_low, got_high) = bounds(&values);
            assert!(
                got_low > low - margin && got_high < high + margin,
                "spacing {spacing:?}: {got_low} to {got_high}, input {low} to {high}"
            );
        }
    }
}
