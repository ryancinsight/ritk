//! Integer decimation must preserve finite physical spacing.
use coeus_core::SequentialBackend;
use ritk_filter::{BinShrinkImageFilter, DownsampleFilter, NativeMultiResolutionPyramid};
use ritk_image::Image;
use ritk_spatial::{Direction, InvalidSpacing, Point, Spacing};
use tracing_subscriber::fmt::format::FmtSpan;

type Volume = Image<f32, SequentialBackend, 3>;
type Pyramid = NativeMultiResolutionPyramid<SequentialBackend>;
const STRIDE: [usize; 3] = [1, 2, 1];

fn capture() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    )
}

fn volume(step: f64) -> Volume {
    tracing::info_span!("arrange", step).in_scope(|| {
        Image::from_flat_on(
            vec![11.0, 13.0, 17.0],
            [1, 3, 1],
            Point::origin(),
            Spacing::new([0.5, step, 1.25]),
            Direction::identity(),
            &SequentialBackend,
        )
        .expect("three finite steps and three samples")
    })
}

fn assert_overflow<T>(result: anyhow::Result<T>) {
    let Err(error) = result else {
        panic!("accepted infinite spacing")
    };
    let invalid = error
        .downcast_ref::<InvalidSpacing>()
        .expect("spacing error");
    assert_eq!((invalid.index, invalid.value), (1, f64::INFINITY));
}

fn samples(volume: &Volume) -> &[f32] {
    volume.data_slice().expect("contiguous samples")
}

#[test]
fn last_finite_double_preserves_grid_and_samples() {
    let _trace = capture();
    // MAX / 2 is exactly representable. The retained indices are 0 and 2.
    let input = volume(f64::MAX / 2.0);
    let act = tracing::info_span!("act");
    let direct = act.in_scope(|| DownsampleFilter::new(STRIDE.to_vec()).apply(&input));
    let pyramid = act
        .in_scope(|| Pyramid::new(&input, &[STRIDE], &[[0.0; 3]], &SequentialBackend))
        .expect("doubling MAX / 2 reaches MAX");
    let _assert = tracing::info_span!("assert").entered();
    for result in [&direct, pyramid.get_level(0)] {
        assert_eq!(result.shape(), [1, 2, 1]);
        assert_eq!(result.spacing().to_array(), [0.5, f64::MAX, 1.25]);
        assert_eq!(samples(result), [11.0, 17.0]);
    }
}

#[test]
fn pyramid_rejects_first_overflow_without_changing_input() {
    let _trace = capture();
    // The next step is 2^1023. The exact product 2^1024 is outside binary64.
    let step = (f64::MAX / 2.0).next_up();
    let input = volume(step);
    let result = tracing::info_span!("act").in_scope(|| {
        Pyramid::new(
            &input,
            &[[1; 3], STRIDE],
            &[[0.0; 3]; 2],
            &SequentialBackend,
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_overflow(result);
    assert_eq!(input.spacing().to_array(), [0.5, step, 1.25]);
    assert_eq!(samples(&input), [11.0, 13.0, 17.0]);
}

#[test]
#[should_panic(expected = "DownsampleFilter spacing overflow")]
fn infallible_filter_stops_before_returning_invalid_geometry() {
    let _trace = capture();
    let input = volume((f64::MAX / 2.0).next_up());
    let _act = tracing::info_span!("act").entered();
    let _assert = tracing::info_span!("assert").entered();
    DownsampleFilter::new(STRIDE.to_vec()).apply(&input);
}

#[test]
fn bin_centers_share_the_checked_step_and_respect_truncation() {
    let _trace = capture();
    let input = volume(f64::MAX / 2.0);
    let bins = BinShrinkImageFilter::new(STRIDE.to_vec());
    let act = tracing::info_span!("act");
    let direct = act.in_scope(|| bins.apply(&input));
    let native = act
        .in_scope(|| bins.apply_native(&input, &SequentialBackend))
        .expect("finite bin spacing");
    let _assert = tracing::info_span!("assert").entered();
    for result in [direct, native] {
        assert_eq!(result.shape(), [1, 1, 1]);
        assert_eq!(samples(&result), [12.0]);
        assert_eq!(result.spacing().to_array(), [0.5, f64::MAX, 1.25]);
        assert_eq!(result.origin()[1], f64::MAX / 4.0);
    }
}

#[test]
fn native_bins_reject_overflow_even_for_empty_output() {
    let _trace = capture();
    let input = volume((f64::MAX / 2.0).next_up());
    for stride in [2, 4] {
        let result = tracing::info_span!("act", stride).in_scope(|| {
            BinShrinkImageFilter::new(vec![1, stride, 1]).apply_native(&input, &SequentialBackend)
        });
        let _assert = tracing::info_span!("assert").entered();
        assert_overflow(result);
    }
}

#[test]
#[should_panic(expected = "BinShrinkImageFilter spacing overflow")]
fn infallible_bins_reject_overflow() {
    let _trace = capture();
    let input = volume((f64::MAX / 2.0).next_up());
    let _act = tracing::info_span!("act").entered();
    let _assert = tracing::info_span!("assert").entered();
    BinShrinkImageFilter::new(STRIDE.to_vec()).apply(&input);
}
