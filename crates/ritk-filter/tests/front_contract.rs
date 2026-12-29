//! Analytic one-dimensional fronts embedded in an anisotropic 3-D grid.
use coeus_core::SequentialBackend;
use ritk_filter::{FastMarchingFilter, ReinitializeLevelSetFilter};
use ritk_image::test_support::make_image_with_spacing;
use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn missing_axes_and_an_impassable_voxel() -> anyhow::Result<()> {
    let _trace = trace();
    let (speed, filter) = info_span!("arrange").in_scope(|| {
        let speed = make_image_with_spacing::<f32, SequentialBackend, 3>(
            vec![2., 2., 2., 0., 2.],
            [1, 5, 1],
            [8., 4., 2.],
        );
        (speed, FastMarchingFilter::new(vec![[0, 1, 0]]))
    });
    let (host, native) = info_span!("act").in_scope(|| {
        (
            filter.apply(&speed),
            filter.apply_native(&speed, &SequentialBackend),
        )
    });
    let _assert = info_span!("assert").entered();
    // Four millimetres at two millimetres per time unit. No path crosses F = 0.
    for image in [host, native?] {
        assert_eq!(image.data_slice()?, &[2., 0., 2., f32::MAX, f32::MAX]);
    }
    Ok(())
}

#[test]
fn signed_distance_on_and_between_grid_planes() -> anyhow::Result<()> {
    let _trace = trace();
    // phi(i) = 4i - 8 on a line with 2 mm pitch. The signed distance
    // at sample i is (phi(i) - level) / 2, exact for both dyadic levels.
    for level in [2., 0.] {
        let (field, filter) = info_span!("arrange", level).in_scope(|| {
            let field = make_image_with_spacing::<f32, SequentialBackend, 3>(
                vec![-8., -4., 0., 4., 8.],
                [1, 1, 5],
                [8., 4., 2.],
            );
            (field, ReinitializeLevelSetFilter::new(level))
        });
        let (host, native) = info_span!("act", level).in_scope(|| {
            (
                filter.apply(&field),
                filter.apply_native(&field, &SequentialBackend),
            )
        });
        let _assert = info_span!("assert", level).entered();
        for image in [host?, native?] {
            assert_eq!(image.spacing(), field.spacing());
            let values = image.data_slice()?;
            assert_eq!(values.len(), 5);
            for (&sample, &distance) in field.data_slice()?.iter().zip(values) {
                assert_eq!(f64::from(distance), (f64::from(sample) - level) / 2.);
            }
        }
    }
    Ok(())
}

#[test]
fn exact_samples_and_strict_crossings_have_distinct_ownership() -> anyhow::Result<()> {
    use ritk_filter::reinitialize_level_set::LevelSetBoundary;
    let _trace = trace();
    let (field, filter) = info_span!("arrange").in_scope(|| {
        let field = make_image_with_spacing::<f32, SequentialBackend, 3>(
            vec![-2., -1., 0., 1., 2., 1., -1.],
            [1, 1, 7],
            [8., 4., 2.],
        );
        (field, ReinitializeLevelSetFilter::new(0.))
    });
    // The exact zero is at x=4 mm. The strict cut is at x=11 mm.
    // At x=6 mm their distances are 2 and 5 mm, respectively.
    for (boundary, expected) in [
        (LevelSetBoundary::Shared, [-4., -2., -0., 2., 3., 1., -1.]),
        (LevelSetBoundary::Itk, [-4., -2., -0., 5., 3., 1., -1.]),
    ] {
        let (host, native) = info_span!("act", ?boundary).in_scope(|| {
            (
                filter.apply_with_boundary(&field, boundary),
                filter.apply_native_with_boundary(&field, &SequentialBackend, boundary),
            )
        });
        let _assert = info_span!("assert", ?boundary).entered();
        for image in [host?, native?] {
            assert_eq!(image.data_slice()?, &expected);
            assert!(image.data_slice()?[2].is_sign_negative());
        }
    }
    Ok(())
}
