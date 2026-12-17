//! #1471: every binary operation in this module reads the mask through one
//! predicate (`v > 0.5`) and writes binary `{0, 1}` output, via the shared
//! `ritk_filter::morphology` cores.

use super::{
    BinaryClosing, BinaryDilation, BinaryErosion, BinaryFillHoles, BinaryOpening,
    MorphologicalOperation,
};
use ritk_image::test_support::make_image;
use ritk_image::Image;

type B = coeus_core::SequentialBackend;
const N: usize = 11;

/// Hollow sphere shell `2 < r ≤ 4` with an enclosed cavity.
fn shell(value: f32) -> Image<f32, B, 3> {
    let c = (N / 2) as f32;
    let values = (0..N * N * N)
        .map(|i| {
            let (z, y, x) = ((i / (N * N)) as f32, ((i / N) % N) as f32, (i % N) as f32);
            let r = ((z - c).powi(2) + (y - c).powi(2) + (x - c).powi(2)).sqrt();
            if r > 2.0 && r <= 4.0 {
                value
            } else {
                0.0
            }
        })
        .collect();
    make_image(values, [N; 3])
}

fn values(image: &Image<f32, B, 3>) -> Vec<f32> {
    image.data().to_vec().expect("host tensor")
}

fn run_all(mask: &Image<f32, B, 3>) -> [Vec<f32>; 5] {
    [
        values(&BinaryErosion::new(1).apply(mask)),
        values(&BinaryDilation::new(1).apply(mask)),
        values(&MorphologicalOperation::apply(&BinaryOpening::new(1), mask)),
        values(&MorphologicalOperation::apply(&BinaryClosing::new(1), mask)),
        values(&BinaryFillHoles.apply(mask)),
    ]
}

#[test]
fn every_operation_is_binary_and_value_independent() {
    let reference = run_all(&shell(1.0));
    assert!(reference[4].iter().filter(|&&v| v == 1.0).count() > 0);
    for value in [2.0, 255.0, 0.75] {
        let got = run_all(&shell(value));
        for (op, (out, expected)) in got.iter().zip(&reference).enumerate() {
            assert!(
                out.iter().all(|&v| v == 0.0 || v == 1.0),
                "op {op} non-binary"
            );
            assert_eq!(out, expected, "op {op}, mask value {value}");
        }
    }
}

#[test]
fn half_is_background_for_fill_holes_and_closing_alike() {
    // Before #1471 fill-holes counted 0.5 as foreground (`v < 0.5` was
    // background) and closing used `v >= 0.5`, while erosion used `v > 0.5`.
    for out in run_all(&shell(0.5)) {
        assert!(out.iter().all(|&v| v == 0.0));
    }
}
