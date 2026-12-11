//! Time-intensity curve and integer-shift mask subtraction for one dynamic series.
//!
//! A frame's time is an [`aequitas`] time. Zero is a real instant, and two
//! frames that share an instant are rejected. Intensity stays in the caller's
//! sample units. A pixel shift names its row and column separately.

use std::cmp::Ordering;

use aequitas::systems::si::quantities::Time;

/// One frame of a dynamic series and the samples inside the chosen region.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedFrame<'a> {
    /// Acquisition instant. A missing clock value is not represented by zero.
    pub time: Time,
    /// Intensities inside the region, in the frame's stored sample units.
    pub samples: &'a [f64],
}

/// Mean region intensity at one acquisition instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeIntensityPoint {
    /// Acquisition instant of the frame.
    pub time: Time,
    /// Arithmetic mean of that frame's region samples.
    pub mean: f64,
}

/// Integer translation applied to a mask before it is subtracted.
///
/// Positive `rows` reads the mask from a smaller row index, which moves the
/// mask toward increasing row. `columns` does the same along a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PixelShift {
    /// Row translation, in pixels.
    pub rows: i32,
    /// Column translation, in pixels.
    pub columns: i32,
}

impl PixelShift {
    /// Shift that leaves every mask pixel on its source index.
    pub const IDENTITY: Self = Self {
        rows: 0,
        columns: 0,
    };

    /// A shift of `rows` and `columns` pixels.
    #[must_use]
    pub const fn new(rows: i32, columns: i32) -> Self {
        Self { rows, columns }
    }
}

/// Why a dynamic-series measurement was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DynamicSeriesError {
    /// The series contained no frames.
    #[error("dynamic series has no frames")]
    EmptySeries,
    /// A region contained no samples.
    #[error("region of interest has no samples")]
    EmptyRegion,
    /// A time or intensity was NaN or infinite.
    #[error("dynamic series sample is not finite")]
    NonFiniteSample,
    /// Two frames resolved to the same instant.
    #[error("two frames share one acquisition time")]
    DuplicateTime,
    /// The frame and the mask do not contain the same number of pixels.
    #[error("frame and mask lengths differ")]
    ShapeMismatch,
    /// The column count does not tile the frame.
    #[error("column count does not tile the frame")]
    InvalidGeometry,
}

/// Mean region intensity of each frame, ordered by acquisition time.
///
/// # Errors
///
/// Returns [`DynamicSeriesError::EmptySeries`] when `frames` is empty,
/// [`DynamicSeriesError::EmptyRegion`] when a frame has no samples,
/// [`DynamicSeriesError::NonFiniteSample`] for a non-finite time or sample,
/// and [`DynamicSeriesError::DuplicateTime`] when two frames share an instant.
pub fn time_intensity_curve(
    frames: &[TimedFrame<'_>],
) -> Result<Vec<TimeIntensityPoint>, DynamicSeriesError> {
    if frames.is_empty() {
        return Err(DynamicSeriesError::EmptySeries);
    }
    let mut points = Vec::with_capacity(frames.len());
    for frame in frames {
        if !frame.time.as_base().is_finite() {
            return Err(DynamicSeriesError::NonFiniteSample);
        }
        points.push(TimeIntensityPoint {
            time: frame.time,
            mean: region_mean(frame.samples)?,
        });
    }
    points.sort_by(|left, right| left.time.as_base().total_cmp(right.time.as_base()));
    if points
        .windows(2)
        .any(|pair| pair[0].time.as_base().total_cmp(pair[1].time.as_base()) == Ordering::Equal)
    {
        return Err(DynamicSeriesError::DuplicateTime);
    }
    Ok(points)
}

/// Subtract `mask` from `frame` after translating the mask by `shift`.
///
/// Both buffers are row-major and share `columns` columns. A mask sample that
/// lands outside the frame contributes nothing, so the output keeps the frame
/// sample there. `frame - mask` is in the same sample units as the inputs.
///
/// # Errors
///
/// Returns [`DynamicSeriesError::ShapeMismatch`] when the buffers differ in
/// length, [`DynamicSeriesError::InvalidGeometry`] when `columns` does not
/// tile that length, and [`DynamicSeriesError::NonFiniteSample`] when a
/// consumed sample is not finite.
pub fn subtract_shifted_mask(
    frame: &[f64],
    mask: &[f64],
    columns: usize,
    shift: PixelShift,
) -> Result<Vec<f64>, DynamicSeriesError> {
    if frame.len() != mask.len() {
        return Err(DynamicSeriesError::ShapeMismatch);
    }
    let rows = tiled_rows(frame.len(), columns)?;
    let mut output = Vec::with_capacity(frame.len());
    for (index, sample) in frame.iter().copied().enumerate() {
        if !sample.is_finite() {
            return Err(DynamicSeriesError::NonFiniteSample);
        }
        let row = index / columns;
        let column = index % columns;
        let difference = match mask_at(mask, rows, columns, row, column, shift)? {
            Some(mask_sample) => sample - mask_sample,
            None => sample,
        };
        if !difference.is_finite() {
            return Err(DynamicSeriesError::NonFiniteSample);
        }
        output.push(difference);
    }
    Ok(output)
}

/// Integer shift, within `radius` pixels, that best aligns `mask` onto `frame`.
///
/// The score is the sum of squared differences over the overlapping pixels.
/// Equal scores keep the shift with the smaller L1 magnitude, then the
/// lexicographically smaller `(rows, columns)`. The zero shift is therefore
/// the one retained when every translation matches equally.
///
/// # Errors
///
/// Returns [`DynamicSeriesError::ShapeMismatch`] when the buffers differ in
/// length, [`DynamicSeriesError::InvalidGeometry`] when `columns` does not
/// tile that length or `radius` does not fit in `i32`, and
/// [`DynamicSeriesError::NonFiniteSample`] when any sample is not finite.
pub fn integer_mask_shift(
    frame: &[f64],
    mask: &[f64],
    columns: usize,
    radius: u32,
) -> Result<PixelShift, DynamicSeriesError> {
    if frame.len() != mask.len() {
        return Err(DynamicSeriesError::ShapeMismatch);
    }
    let rows = tiled_rows(frame.len(), columns)?;
    if frame.iter().any(|sample| !sample.is_finite())
        || mask.iter().any(|sample| !sample.is_finite())
    {
        return Err(DynamicSeriesError::NonFiniteSample);
    }
    let radius = i32::try_from(radius).map_err(|_| DynamicSeriesError::InvalidGeometry)?;
    let mut best = PixelShift::IDENTITY;
    let mut best_ssd = overlap_ssd(frame, mask, rows, columns, best)?
        .ok_or(DynamicSeriesError::InvalidGeometry)?;
    for row_shift in -radius..=radius {
        for column_shift in -radius..=radius {
            let shift = PixelShift::new(row_shift, column_shift);
            let Some(ssd) = overlap_ssd(frame, mask, rows, columns, shift)? else {
                continue;
            };
            if prefer_shift(ssd, shift, best_ssd, best) {
                best_ssd = ssd;
                best = shift;
            }
        }
    }
    Ok(best)
}

fn region_mean(samples: &[f64]) -> Result<f64, DynamicSeriesError> {
    if samples.is_empty() {
        return Err(DynamicSeriesError::EmptyRegion);
    }
    let mut sum = 0.0;
    for sample in samples {
        if !sample.is_finite() {
            return Err(DynamicSeriesError::NonFiniteSample);
        }
        sum += sample;
    }
    let mean = sum / samples.len() as f64;
    mean.is_finite()
        .then_some(mean)
        .ok_or(DynamicSeriesError::NonFiniteSample)
}

fn tiled_rows(len: usize, columns: usize) -> Result<usize, DynamicSeriesError> {
    if columns == 0 || len == 0 || !len.is_multiple_of(columns) {
        Err(DynamicSeriesError::InvalidGeometry)
    } else {
        Ok(len / columns)
    }
}

fn mask_at(
    mask: &[f64],
    rows: usize,
    columns: usize,
    row: usize,
    column: usize,
    shift: PixelShift,
) -> Result<Option<f64>, DynamicSeriesError> {
    let Some(source) = source_index(rows, columns, row, column, shift) else {
        return Ok(None);
    };
    let sample = mask[source];
    if !sample.is_finite() {
        return Err(DynamicSeriesError::NonFiniteSample);
    }
    Ok(Some(sample))
}

fn source_index(
    rows: usize,
    columns: usize,
    row: usize,
    column: usize,
    shift: PixelShift,
) -> Option<usize> {
    let source_row = i64::try_from(row).ok()? - i64::from(shift.rows);
    let source_column = i64::try_from(column).ok()? - i64::from(shift.columns);
    if source_row < 0 || source_column < 0 {
        return None;
    }
    let source_row = usize::try_from(source_row).ok()?;
    let source_column = usize::try_from(source_column).ok()?;
    if source_row >= rows || source_column >= columns {
        return None;
    }
    source_row.checked_mul(columns)?.checked_add(source_column)
}

fn overlap_ssd(
    frame: &[f64],
    mask: &[f64],
    rows: usize,
    columns: usize,
    shift: PixelShift,
) -> Result<Option<f64>, DynamicSeriesError> {
    let mut sum = 0.0;
    let mut count = 0_usize;
    for index in 0..frame.len() {
        let Some(source) = source_index(rows, columns, index / columns, index % columns, shift)
        else {
            continue;
        };
        let difference = frame[index] - mask[source];
        if !difference.is_finite() {
            return Err(DynamicSeriesError::NonFiniteSample);
        }
        sum += difference * difference;
        count += 1;
    }
    if count == 0 {
        return Ok(None);
    }
    sum.is_finite()
        .then_some(Some(sum))
        .ok_or(DynamicSeriesError::NonFiniteSample)
}

fn prefer_shift(ssd: f64, shift: PixelShift, best_ssd: f64, best: PixelShift) -> bool {
    match ssd.total_cmp(&best_ssd) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => shift_rank(shift) < shift_rank(best),
    }
}

fn shift_rank(shift: PixelShift) -> (i32, i32, i32) {
    (
        shift.rows.abs().saturating_add(shift.columns.abs()),
        shift.rows,
        shift.columns,
    )
}

#[cfg(test)]
#[path = "dynamic_tests.rs"]
mod tests;
