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

/// A one-pixel border is stored padding. The interior is a constant 40 HU.
fn bordered(side: usize, border: usize) -> (Vec<f32>, impl Fn(usize) -> bool) {
    let mut pixels = vec![40.0_f32; side * side];
    let mut padding = vec![false; side * side];
    for row in 0..side {
        for col in 0..side {
            if row < border || col < border || row >= side - border || col >= side - border {
                let index = row * side + col;
                pixels[index] = -3024.0;
                padding[index] = true;
            }
        }
    }
    (pixels, move |index| padding[index])
}

#[test]
fn full_slice_roi_excludes_a_padded_border_and_an_interior_roi_is_unchanged() {
    let side = 512;
    let (pixels, is_padding) = bordered(side, 1);
    let full = Annotation::compute_roi_rect_population(
        [0.0, 0.0],
        [side as f32, side as f32],
        &pixels,
        side,
        side,
        [1.0, 1.0],
        &is_padding,
    );
    let interior = (side - 2) * (side - 2);
    let border = side * side - interior;
    assert_eq!(full.count, interior);
    assert_eq!(full.excluded, border);
    assert_eq!(full.mean, 40.0);
    assert_eq!(full.standard_deviation, 0.0);
    assert_eq!(full.min, 40.0);
    assert_eq!(full.max, 40.0);

    let small = Annotation::compute_roi_rect_population(
        [10.0, 10.0],
        [20.0, 20.0],
        &pixels,
        side,
        side,
        [1.0, 1.0],
        &is_padding,
    );
    let unchanged = Annotation::compute_roi_rect_stats(
        [10.0, 10.0],
        [20.0, 20.0],
        &pixels,
        side,
        side,
        [1.0, 1.0],
    );
    assert_eq!(small.excluded, 0);
    assert_eq!(
        (small.mean, small.standard_deviation, small.min, small.max),
        (unchanged.0, unchanged.1, unchanged.2, unchanged.3)
    );
}

#[test]
fn ellipse_roi_excludes_a_padded_border_from_n_mean_and_min() {
    let side = 8;
    let (pixels, is_padding) = bordered(side, 1);
    let corners = ([0.0, 0.0], [side as f32, side as f32]);
    let (_, _, all) = Annotation::compute_roi_ellipse_population(
        corners.0,
        corners.1,
        &pixels,
        side,
        side,
        [1.0, 1.0],
        |_| false,
    );
    let (_, _, measured) = Annotation::compute_roi_ellipse_population(
        corners.0,
        corners.1,
        &pixels,
        side,
        side,
        [1.0, 1.0],
        &is_padding,
    );
    // The inscribed ellipse reaches the border, so unmasked stats see padding.
    assert_eq!(all.min, -3024.0);
    assert!(measured.excluded > 0);
    assert_eq!(measured.count + measured.excluded, all.count);
    assert_eq!(
        (
            measured.mean,
            measured.standard_deviation,
            measured.min,
            measured.max
        ),
        (40.0, 0.0, 40.0, 40.0)
    );
}
