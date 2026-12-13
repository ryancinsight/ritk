//! Boundary cases for integer threshold spans.
use coeus_core::SequentialBackend;
use ritk_image::test_support::make_image;
use ritk_segmentation::ThresholdMaximumConnectedComponentsFilter;
use ritk_tensor_ops::extract_vec_infallible;
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn tmcc_preserves_lower_midpoints_across_the_signed_range() -> anyhow::Result<()> {
    let _trace = trace();
    let _scope = info_span!("tmcc", backend = "SequentialBackend").entered();
    let bound = 2.0_f32.powi(62);
    // Increasing lines have one component throughout. Ties halve the
    // bracket to the left. The span 2^63 ends at 2. Saturating the
    // extreme floats gives 2^64 − 1, which halves down to 1 instead.
    for (values, upper_boundary, expected) in [
        ([-bound, 0.0, bound], None, [0.0, 1.0, 1.0]),
        ([-f32::MAX, 0.0, f32::MAX], None, [1.0; 3]),
        ([-2.0, -2.0, -1.0], None, [1.0; 3]),
        ([1.0, 2.0, 3.0], Some(i64::MIN), [0.0; 3]),
    ] {
        let arrange = info_span!("arrange", ?values, ?upper_boundary).entered();
        let image = make_image::<_, SequentialBackend, 3>(values.to_vec(), [1, 1, 3]);
        let filter = ThresholdMaximumConnectedComponentsFilter {
            upper_boundary,
            ..Default::default()
        };
        drop(arrange);
        let act = info_span!("act").entered();
        let result = filter.apply(&image);
        let native = filter.apply_native(&image, &SequentialBackend)?;
        drop(act);
        let _assert = info_span!("assert").entered();
        assert_eq!(extract_vec_infallible(&result).0, expected);
        assert_eq!(extract_vec_infallible(&native).0, expected);
    }
    Ok(())
}
