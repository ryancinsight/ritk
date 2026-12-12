//! Regression tests (#1234): shared-edge crossings are computed once, so
//! contours close and never end in the interior.

use super::*;

use ritk_image::test_support as ts;

type B = coeus_core::SequentialBackend;

/// Count open-polyline ends that are not on the image border. Every
/// interior edge crossing is shared by two cells, so a correct assembly
/// never ends a polyline in the interior.
fn interior_dangling_ends(contours: &[Contour], ny: usize, nx: usize) -> usize {
    let on_border = |p: &ContourPoint| {
        p.y == 0.0 || p.x == 0.0 || p.y == (ny - 1) as f32 || p.x == (nx - 1) as f32
    };
    contours
        .iter()
        .filter(|c| c.first() != c.last())
        .flat_map(|c| [c[0], c[c.len() - 1]])
        .filter(|p| !on_border(p))
        .count()
}

/// Regression (#1234): a single smooth blob, scaled so that `t` and
/// `1 − t′` round differently in f32, must give one closed contour at
/// every level.
#[test]
fn scaled_blob_gives_one_closed_contour_at_every_level() {
    let n = 64usize;
    let data: Vec<f32> = (0..n * n)
        .map(|i| {
            let (y, x) = ((i / n) as f64, (i % n) as f64);
            let g = (-((x - 31.3).powi(2) + (y - 30.7).powi(2)) / (2.0 * 144.0)).exp();
            (g * 1000.0 + 0.123) as f32
        })
        .collect();
    let image = ts::make_image::<f32, B, 3>(data, [1, n, n]);
    for level in [0.1_f32, 0.37, 0.5, 0.9] {
        let filter = ContourExtractor2DImageFilter {
            contour_value: level * 1000.0 + 0.123,
        };
        let contours = filter.apply(&image);
        assert_eq!(
            contours.len(),
            1,
            "level {level}: {} pieces",
            contours.len()
        );
        let c = &contours[0];
        assert_eq!(c.first(), c.last(), "level {level}: contour must be closed");
        let native = filter
            .apply_native(&image, &B::default())
            .expect("native contour");
        assert_eq!(native, contours, "level {level}: native path differs");
    }
}

/// Regression (#1234): on noisy data no polyline may end in the interior.
#[test]
fn noisy_image_has_no_interior_dangling_ends() {
    let n = 64usize;
    // Deterministic LCG noise in [63, 137).
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let data: Vec<f32> = (0..n * n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (state >> 40) as f64 / (1u64 << 24) as f64;
            (63.0 + 74.0 * u) as f32
        })
        .collect();
    let image = ts::make_image::<f32, B, 3>(data, [1, n, n]);
    let contours = ContourExtractor2DImageFilter {
        contour_value: 100.3,
    }
    .apply(&image);
    assert!(!contours.is_empty());
    assert_eq!(interior_dangling_ends(&contours, n, n), 0);
}
