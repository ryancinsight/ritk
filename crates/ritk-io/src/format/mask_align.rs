//! Search a pixel grid for the fractional shift that best aligns a mask.
//!
//! The step is a positive pixel count, not a length and not a time. Zero is
//! not a step. Frame clocks stay [`horae::time::Instant`] on the curve type.

use std::cmp::Ordering;

use super::{subtract_fractional_mask, DynamicSeriesError, FractionalPixelShift};

/// Positive spacing of the shift grid, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelStep {
    pixels: f64,
}

impl PixelStep {
    /// A finite step strictly greater than zero.
    ///
    /// # Errors
    ///
    /// Returns [`DynamicSeriesError::InvalidPixelStep`] when `pixels` is not
    /// finite and strictly positive.
    pub const fn new(pixels: f64) -> Result<Self, DynamicSeriesError> {
        if pixels.is_finite() && pixels > 0.0 {
            Ok(Self { pixels })
        } else {
            Err(DynamicSeriesError::InvalidPixelStep)
        }
    }

    /// Step length in pixels.
    #[must_use]
    pub const fn pixels(self) -> f64 {
        self.pixels
    }
}

/// Fractional shift, on a grid of `step` pixels out to `radius` steps, that
/// best aligns `mask` onto `frame`.
///
/// The score is the sum of squared differences after bilinear subtraction.
/// Equal scores keep the smaller L1 shift, then the lexicographically smaller
/// `(rows, columns)`. The zero shift is therefore kept when every grid point
/// matches equally.
///
/// # Errors
///
/// Returns the same geometry and sample errors as
/// [`subtract_fractional_mask`], and [`DynamicSeriesError::InvalidGeometry`]
/// when `radius` does not fit in `i32`.
pub fn align_fractional_mask(
    frame: &[f64],
    mask: &[f64],
    columns: usize,
    radius: u32,
    step: PixelStep,
) -> Result<FractionalPixelShift, DynamicSeriesError> {
    let radius = i32::try_from(radius).map_err(|_| DynamicSeriesError::InvalidGeometry)?;
    let mut best = FractionalPixelShift::IDENTITY;
    let mut best_ssd = alignment_score(frame, mask, columns, best)?;
    let spacing = step.pixels();
    for row_step in -radius..=radius {
        for column_step in -radius..=radius {
            let shift = FractionalPixelShift::new(
                f64::from(row_step) * spacing,
                f64::from(column_step) * spacing,
            )?;
            let ssd = alignment_score(frame, mask, columns, shift)?;
            if prefer(ssd, shift, best_ssd, best) {
                best_ssd = ssd;
                best = shift;
            }
        }
    }
    Ok(best)
}

fn alignment_score(
    frame: &[f64],
    mask: &[f64],
    columns: usize,
    shift: FractionalPixelShift,
) -> Result<f64, DynamicSeriesError> {
    let difference = subtract_fractional_mask(frame, mask, columns, shift)?;
    let mut sum = 0.0;
    for sample in difference {
        sum += sample * sample;
    }
    sum.is_finite()
        .then_some(sum)
        .ok_or(DynamicSeriesError::NonFiniteSample)
}

fn prefer(
    ssd: f64,
    shift: FractionalPixelShift,
    best_ssd: f64,
    best: FractionalPixelShift,
) -> bool {
    match ssd.total_cmp(&best_ssd) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => rank(shift) < rank(best),
    }
}

fn rank(shift: FractionalPixelShift) -> (i64, i64, i64) {
    let rows = ordered_pixels(shift.rows());
    let columns = ordered_pixels(shift.columns());
    (
        rows.saturating_abs()
            .saturating_add(columns.saturating_abs()),
        rows,
        columns,
    )
}

fn ordered_pixels(pixels: f64) -> i64 {
    let scaled = pixels * 1_000_000.0;
    if scaled >= i64::MAX as f64 {
        i64::MAX
    } else if scaled <= i64::MIN as f64 {
        i64::MIN
    } else {
        scaled as i64
    }
}

#[cfg(test)]
mod tests {
    use super::{align_fractional_mask, PixelStep};
    use crate::format::dynamic::{DynamicSeriesError, FractionalPixelShift};

    #[test]
    fn an_integer_step_recovers_the_known_row_shift() {
        let frame = [10.0, 20.0, 30.0, 40.0];
        let mask = [30.0, 40.0, 7.0, 8.0];
        let shift = align_fractional_mask(&frame, &mask, 2, 1, PixelStep::new(1.0).expect("step"))
            .expect("shift");
        assert_eq!(shift.rows(), 1.0);
        assert_eq!(shift.columns(), 0.0);
    }

    #[test]
    fn a_uniform_pair_keeps_the_zero_shift() {
        let flat = [5.0, 5.0, 5.0, 5.0];
        let shift = align_fractional_mask(&flat, &flat, 2, 1, PixelStep::new(0.5).expect("step"))
            .expect("shift");
        assert_eq!(shift, FractionalPixelShift::IDENTITY);
    }

    #[test]
    fn a_non_positive_step_is_rejected() {
        assert_eq!(
            PixelStep::new(0.0).expect_err("zero"),
            DynamicSeriesError::InvalidPixelStep
        );
        assert_eq!(
            PixelStep::new(f64::NAN).expect_err("nan"),
            DynamicSeriesError::InvalidPixelStep
        );
    }
}
