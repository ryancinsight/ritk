use super::{Annotation, MeasurementError};

#[test]
fn roi_population_statistics_are_exact_on_large_uniform_phantom() -> Result<(), MeasurementError> {
    let pixels = vec![3000.0_f32; 512 * 512];
    let rect = Annotation::compute_roi_rect_stats_checked(
        [0.0, 0.0],
        [512.0, 512.0],
        &pixels,
        512,
        512,
        [0.5, 0.75],
    )?;
    assert_eq!(
        (rect.0, rect.1, rect.2, rect.3),
        (3000.0, 0.0, 3000.0, 3000.0)
    );

    let ellipse = Annotation::compute_roi_ellipse_stats_checked(
        [0.0, 0.0],
        [512.0, 512.0],
        &pixels,
        512,
        512,
        [0.5, 0.75],
    )?;
    assert_eq!(
        (ellipse.2, ellipse.3, ellipse.4, ellipse.5),
        (3000.0, 0.0, 3000.0, 3000.0)
    );
    Ok(())
}

#[test]
fn roi_population_statistics_match_a_balanced_two_level_phantom() -> Result<(), MeasurementError> {
    // Both masks are reflection-symmetric in columns, so each selects an
    // equal count from either half independent of ellipse rasterization.
    let pixels: Vec<f32> = (0..512 * 512)
        .map(|i| if i % 512 < 256 { 2999.75 } else { 3000.25 })
        .collect();
    let rect = Annotation::compute_roi_rect_stats_checked(
        [0.0, 0.0],
        [512.0, 512.0],
        &pixels,
        512,
        512,
        [1.0, 1.0],
    )?;
    let ellipse = Annotation::compute_roi_ellipse_stats_checked(
        [0.0, 0.0],
        [512.0, 512.0],
        &pixels,
        512,
        512,
        [1.0, 1.0],
    )?;
    assert_eq!(
        (rect.0, rect.1, rect.2, rect.3),
        (3000.0, 0.25, 2999.75, 3000.25)
    );
    assert_eq!(
        (ellipse.2, ellipse.3, ellipse.4, ellipse.5),
        (3000.0, 0.25, 2999.75, 3000.25)
    );
    Ok(())
}

#[test]
fn roi_population_statistics_reject_a_late_nonfinite_sample() {
    let mut pixels = [3000.0; 25];
    // Pixel (4, 2) lies in the last ellipse row scanned, with finite pixels
    // before it.
    pixels[22] = f32::INFINITY;
    assert!(matches!(
        Annotation::compute_roi_ellipse_stats_checked(
            [0.0, 0.0],
            [5.0, 5.0],
            &pixels,
            5,
            5,
            [1.0, 1.0],
        ),
        Err(MeasurementError::NonFiniteResult {
            kind: "ellipse ROI"
        })
    ));
}
