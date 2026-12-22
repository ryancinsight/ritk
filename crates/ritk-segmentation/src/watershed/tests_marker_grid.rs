//! Gradient/marker grid pairing for marker-controlled watershed (#1620).
//!
//! The pairing check is `Image::ensure_same_physical_space`, ITK's
//! `ImageToImageFilter::VerifyInputInformation` (coordinate tolerance `1e-6`
//! of a spacing, direction tolerance `1e-6`) plus the coordinate map. It used
//! exact `==` on origin, spacing and direction and ignored the map.

use super::*;
use coeus_core::SequentialBackend;
use ritk_core::spatial::{Direction, Point, Spacing};
use ritk_image::test_support::phased_array_image;

type NativeImage = ritk_image::Image<f32, SequentialBackend, 3>;

const SHAPE: [usize; 3] = [1, 1, 3];

fn grid(
    values: Vec<f32>,
    origin: [f64; 3],
    spacing: [f64; 3],
    direction: Direction<3>,
) -> NativeImage {
    NativeImage::from_flat_on(
        values,
        SHAPE,
        Point::new(origin),
        Spacing::new(spacing),
        direction,
        &SequentialBackend,
    )
    .expect("fixture shape matches its values")
}

fn gradient() -> NativeImage {
    grid(
        vec![0.0, 1.0, 0.0],
        [2.0, 3.0, 5.0],
        [0.5, 1.0, 2.0],
        Direction::identity(),
    )
}

fn markers(origin: [f64; 3], spacing: [f64; 3], direction: Direction<3>) -> NativeImage {
    grid(vec![1.0, 0.0, 2.0], origin, spacing, direction)
}

fn run(gradient: &NativeImage, markers: &NativeImage) -> [anyhow::Result<Vec<f32>>; 2] {
    let filter = MarkerControlledWatershed::new();
    let legacy = filter.apply(gradient, markers).and_then(|out| {
        assert_eq!(
            out.origin(),
            gradient.origin(),
            "output keeps the gradient grid"
        );
        Ok(out.data_slice()?.to_vec())
    });
    let native = filter
        .apply_native(gradient, markers, &SequentialBackend)
        .and_then(|out| Ok(out.data_slice()?.to_vec()));
    [legacy, native]
}

#[test]
fn marker_grid_within_itk_tolerance_is_accepted() {
    // 1e-7 is below 1e-6 x the smallest spacing (0.5), so ITK accepts it.
    let nearby = markers(
        [2.0 + 1e-7, 3.0, 5.0 - 1e-7],
        [0.5 + 1e-7, 1.0, 2.0],
        Direction::identity(),
    );
    let exact = run(
        &gradient(),
        &markers([2.0, 3.0, 5.0], [0.5, 1.0, 2.0], Direction::identity()),
    );
    let near = run(&gradient(), &nearby);
    for (near, exact) in near.into_iter().zip(exact) {
        let near = near.expect("a marker grid within tolerance is the same physical space");
        assert_eq!(near, exact.expect("identical grids are accepted"));
    }
}

#[test]
fn marker_grid_outside_tolerance_is_rejected() {
    let swapped = Direction::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    for markers in [
        markers(
            [2.0, 3.0, 5.0 + 1e-3],
            [0.5, 1.0, 2.0],
            Direction::identity(),
        ),
        markers(
            [2.0, 3.0, 5.0],
            [0.5, 1.0, 2.0 + 1e-3],
            Direction::identity(),
        ),
        markers([2.0, 3.0, 5.0], [0.5, 1.0, 2.0], swapped),
    ] {
        for result in run(&gradient(), &markers) {
            let error = result.expect_err("markers on another grid must be rejected");
            assert!(
                error.to_string().starts_with("image grids differ"),
                "{error}"
            );
        }
    }
}

#[test]
fn marker_grid_with_another_coordinate_map_is_rejected() {
    // Same raster, origin, spacing and direction, but beam-space geometry:
    // exact `==` on the three affine fields accepted this pair.
    let beam = phased_array_image();
    let cartesian = NativeImage::from_flat_on(
        vec![0.0; beam.shape().iter().product()],
        beam.shape(),
        *beam.origin(),
        *beam.spacing(),
        *beam.direction(),
        &SequentialBackend,
    )
    .expect("fixture shape matches its values");
    let error = MarkerControlledWatershed::new()
        .apply_native(&beam, &cartesian, &SequentialBackend)
        .expect_err("a different coordinate map is a different physical space");
    assert!(
        error.to_string().starts_with("image grids differ"),
        "{error}"
    );
    let error = MarkerControlledWatershed::new()
        .apply(&beam, &cartesian)
        .expect_err("a different coordinate map is a different physical space");
    assert!(
        error.to_string().starts_with("image grids differ"),
        "{error}"
    );
}
