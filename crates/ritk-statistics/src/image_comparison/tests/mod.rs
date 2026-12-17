use coeus_core::SequentialBackend;
use ritk_image::test_support;
use ritk_image::Image;

type TestBackend = SequentialBackend;

pub(super) fn make_image<const D: usize>(
    data: Vec<f32>,
    dims: [usize; D],
) -> Image<f32, TestBackend, D> {
    test_support::make_image(data, dims)
}

pub(super) const F32_TOL: f32 = 1e-5;
/// Tolerance for physical distances, which survive mm -> m -> mm to ~1e-16.
pub(super) const F64_TOL: f64 = 1e-9;

/// Unwrap a physical distance in millimetres.
pub(super) fn in_mm(distance: anyhow::Result<aequitas::systems::si::quantities::Length>) -> f64 {
    distance
        .expect("surface distance succeeds")
        .in_unit::<aequitas::systems::si::units::Millimeter>()
}

mod native;
mod overlap;
mod quality;
mod surface;
