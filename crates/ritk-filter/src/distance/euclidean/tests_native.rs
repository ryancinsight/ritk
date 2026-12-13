//! Differential coverage: `distance_transform` must be value-identical
//! to the Coeus-generic `DistanceTransformImageFilter::apply` it mirrors —
//! both call the same `euclidean_dt` core (shared harness in `coeus_support`).

use crate::distance::euclidean::{
    DistanceTransformImageFilter, SignedDistanceTransformImageFilter,
};
use crate::distance::DistanceMeasure;
use crate::native_support::assert_coeus_matches_coeus;

fn check(vals: Vec<f32>, dims: [usize; 3]) {
    check_measure(vals, dims, DistanceMeasure::Euclidean);
}

fn check_measure(vals: Vec<f32>, dims: [usize; 3], measure: DistanceMeasure) {
    assert_coeus_matches_coeus(
        vals,
        dims,
        |img| {
            DistanceTransformImageFilter::new()
                .with_measure(measure)
                .apply(img)
                .expect("coeus distance transform")
        },
        |img, backend| {
            DistanceTransformImageFilter::new()
                .with_measure(measure)
                .apply_native(img, backend)
        },
    );
}

#[test]
fn matches_coeus_single_foreground_voxel() {
    let dims = [5usize, 5, 5];
    let mut fg = vec![0.0f32; 5 * 5 * 5];
    fg[0] = 1.0;
    check(fg, dims);
}

#[test]
fn matches_coeus_all_foreground() {
    check(vec![1.0f32; 4 * 4 * 4], [4, 4, 4]);
}

#[test]
fn matches_coeus_all_background() {
    check(vec![0.0f32; 3 * 3 * 3], [3, 3, 3]);
}

#[test]
fn matches_coeus_scattered_foreground() {
    let dims = [6usize, 5, 4];
    let n = dims[0] * dims[1] * dims[2];
    let vals: Vec<f32> = (0..n).map(|i| if i % 7 == 0 { 1.0 } else { 0.0 }).collect();
    check(vals, dims);
}

#[test]
fn squared_measure_matches_coeus() {
    let mut values = vec![0.0; 27];
    values[0] = 1.0;
    check_measure(values, [3, 3, 3], DistanceMeasure::Squared);
}

#[test]
fn signed_matches_coeus() {
    assert_coeus_matches_coeus(
        vec![0.0, 1.0, 0.0],
        [1, 1, 3],
        |image| {
            SignedDistanceTransformImageFilter::new()
                .apply(image)
                .expect("coeus signed distance transform")
        },
        |image, backend| SignedDistanceTransformImageFilter::new().apply_native(image, backend),
    );
}

fn workflow_trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn workflow_envelope_matches_direct_nearest_centres() -> anyhow::Result<()> {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let samples = [(0, 13), (16, 5), (17, 0)];
    let mut data = vec![0.; 18 * 14];
    for (y, x) in samples {
        data[y * 14 + x] = 1.;
    }
    let image = ritk_image::test_support::make_image_with_spacing::<
        f32,
        coeus_core::SequentialBackend,
        3,
    >(data, [1, 18, 14], [1., 0.3, 0.3]);
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let dt =
        DistanceTransformImageFilter::new().apply_native(&image, &coeus_core::SequentialBackend)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    for (i, &actual) in dt.data_slice()?.iter().enumerate() {
        let squared = samples
            .iter()
            .map(|&(y, x)| (i / 14).abs_diff(y).pow(2) + (i % 14).abs_diff(x).pow(2))
            .min()
            .expect("three points");
        let mm = (squared as f64).sqrt() * 0.3;
        assert_eq!(actual, mm as f32, "index {i}");
        assert_eq!(actual <= 5., mm <= 5.);
    }
    Ok(())
}
