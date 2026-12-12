use super::{
    integer_mask_shift, subtract_fractional_mask, subtract_shifted_mask, time_intensity_curve,
    DynamicSeriesError, FractionalPixelShift, PixelShift, TimedFrame,
};
use aequitas::systems::si::quantities::Time;
use horae::time::{Instant, TimeError};

fn at(seconds: f64, samples: &[f64]) -> TimedFrame<'_> {
    TimedFrame {
        time: Instant::new(Time::from_base(seconds)).expect("finite instant"),
        samples,
    }
}

#[test]
fn curve_orders_frames_by_time_and_averages_the_region() {
    let frames = [
        at(2.0, &[4.0, 6.0]),
        at(0.0, &[10.0, 20.0, 30.0]),
        at(1.0, &[7.0]),
    ];
    let curve = time_intensity_curve(&frames).expect("curve");
    let seconds: Vec<f64> = curve
        .iter()
        .map(|point| *point.time.as_time().as_base())
        .collect();
    let means: Vec<f64> = curve.iter().map(|point| point.mean).collect();
    assert_eq!(seconds, [0.0, 1.0, 2.0]);
    assert_eq!(means, [20.0, 7.0, 5.0]);
}

#[test]
fn a_zero_time_stays_distinct_from_a_later_frame() {
    let curve = time_intensity_curve(&[at(0.0, &[3.0]), at(5.0, &[9.0])]).expect("curve");
    assert_eq!(*curve[0].time.as_time().as_base(), 0.0);
    assert_eq!(curve[0].mean, 3.0);
    assert_eq!(curve[1].mean, 9.0);
}

#[test]
fn duplicate_empty_and_non_finite_frames_are_rejected() {
    assert_eq!(
        time_intensity_curve(&[]).expect_err("empty"),
        DynamicSeriesError::EmptySeries
    );
    assert_eq!(
        time_intensity_curve(&[at(1.0, &[])]).expect_err("empty region"),
        DynamicSeriesError::EmptyRegion
    );
    assert_eq!(
        time_intensity_curve(&[at(1.0, &[1.0]), at(1.0, &[2.0])]).expect_err("duplicate"),
        DynamicSeriesError::DuplicateTime
    );
    assert_eq!(
        time_intensity_curve(&[at(1.0, &[f64::NAN])]).expect_err("nan"),
        DynamicSeriesError::NonFiniteSample
    );
    assert_eq!(
        Instant::new(Time::from_base(f64::INFINITY)).expect_err("infinite time"),
        TimeError::NonFinite
    );
}

#[test]
fn subtraction_uses_the_named_pixel_shift() {
    let frame = [10.0, 20.0, 30.0, 40.0];
    let mask = [1.0, 2.0, 3.0, 4.0];
    let difference =
        subtract_shifted_mask(&frame, &mask, 2, PixelShift::new(0, 1)).expect("difference");
    assert_eq!(difference, [10.0, 19.0, 30.0, 37.0]);
    let identity = subtract_shifted_mask(&frame, &mask, 2, PixelShift::IDENTITY).expect("identity");
    assert_eq!(identity, [9.0, 18.0, 27.0, 36.0]);
}

#[test]
fn a_fractional_shift_matches_the_integer_shift_and_a_half_pixel() {
    let frame = [10.0, 20.0, 30.0, 40.0];
    let mask = [1.0, 2.0, 3.0, 4.0];
    let whole = FractionalPixelShift::new(0.0, 1.0).expect("finite");
    let fractional = subtract_fractional_mask(&frame, &mask, 2, whole).expect("whole");
    let integer = subtract_shifted_mask(&frame, &mask, 2, PixelShift::new(0, 1)).expect("integer");
    assert_eq!(fractional, integer);
    let half = FractionalPixelShift::new(0.0, 0.5).expect("half");
    let blended = subtract_fractional_mask(&frame, &mask, 2, half).expect("blend");
    // Column 0 has a mask corner outside the frame, so the frame sample stays.
    assert_eq!(blended, [10.0, 18.5, 30.0, 36.5]);
    assert_eq!(
        FractionalPixelShift::new(f64::NAN, 0.0).expect_err("nan shift"),
        DynamicSeriesError::NonFiniteShift
    );
}

#[test]
fn a_half_pixel_shift_of_identical_flats_keeps_the_uncovered_edge() {
    let image = [1000.0; 6];
    let shift = FractionalPixelShift::new(0.0, 0.5).expect("half");
    let difference = subtract_fractional_mask(&image, &image, 3, shift).expect("difference");
    assert_eq!(difference, [1000.0, 0.0, 0.0, 1000.0, 0.0, 0.0]);
}

#[test]
fn integer_search_recovers_a_known_shift_and_prefers_zero_when_tied() {
    let frame = [10.0, 20.0, 30.0, 40.0];
    let mask = [30.0, 40.0, 7.0, 8.0];
    assert_eq!(
        integer_mask_shift(&frame, &mask, 2, 1).expect("shift"),
        PixelShift::new(1, 0)
    );
    let flat = [5.0, 5.0, 5.0, 5.0];
    assert_eq!(
        integer_mask_shift(&flat, &flat, 2, 1).expect("tied"),
        PixelShift::IDENTITY
    );
}

#[test]
fn mismatched_shapes_and_a_non_finite_mask_are_rejected() {
    let frame = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        subtract_shifted_mask(&frame, &[1.0, 2.0], 2, PixelShift::IDENTITY).expect_err("shape"),
        DynamicSeriesError::ShapeMismatch
    );
    assert_eq!(
        subtract_shifted_mask(&frame, &frame, 3, PixelShift::IDENTITY).expect_err("columns"),
        DynamicSeriesError::InvalidGeometry
    );
    let mut mask = frame;
    mask[0] = f64::NAN;
    assert_eq!(
        subtract_shifted_mask(&frame, &mask, 2, PixelShift::IDENTITY).expect_err("nan mask"),
        DynamicSeriesError::NonFiniteSample
    );
}
