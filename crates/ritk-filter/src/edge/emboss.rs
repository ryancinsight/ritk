//! North-west emboss of one displayed plane.
//!
//! The kernel is the correlation
//!
//! ```text
//! -2  -1   0
//! -1   1   1
//!  0   1   2
//! ```
//!
//! Its weights sum to 1, so a constant plane is unchanged. Samples outside
//! the plane are replicated from the nearest edge. The weights are
//! dimensionless and the samples stay in the caller's intensity units.
//! This filter has no clock, so it does not use a horae instant.

/// Why an emboss of one plane was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EmbossError {
    /// The plane contained no samples.
    #[error("emboss plane is empty")]
    Empty,
    /// The column count does not tile the plane.
    #[error("column count does not tile the emboss plane")]
    InvalidGeometry,
    /// A sample was NaN or infinite.
    #[error("emboss sample is not finite")]
    NonFinite,
}

const KERNEL: [f64; 9] = [-2.0, -1.0, 0.0, -1.0, 1.0, 1.0, 0.0, 1.0, 2.0];

/// Correlate `samples` with the north-west emboss kernel.
///
/// `samples` is row-major with `columns` columns. The result has the same
/// length and the same intensity units.
///
/// # Errors
///
/// Returns [`EmbossError::Empty`] for an empty plane,
/// [`EmbossError::InvalidGeometry`] when `columns` does not tile it, and
/// [`EmbossError::NonFinite`] when a sample is not finite.
pub fn emboss_plane(samples: &[f32], columns: usize) -> Result<Vec<f32>, EmbossError> {
    let rows = tiled_rows(samples.len(), columns)?;
    if samples.iter().any(|sample| !sample.is_finite()) {
        return Err(EmbossError::NonFinite);
    }
    let mut output = Vec::with_capacity(samples.len());
    for row in 0..rows {
        for column in 0..columns {
            let mut sum = 0.0;
            for offset_row in -1..=1 {
                for offset_column in -1..=1 {
                    let weight = KERNEL[((offset_row + 1) * 3 + (offset_column + 1)) as usize];
                    let sample = replicated(
                        samples,
                        columns,
                        rows,
                        row,
                        column,
                        offset_row,
                        offset_column,
                    );
                    sum += weight * sample;
                }
            }
            output.push(sum as f32);
        }
    }
    Ok(output)
}

fn tiled_rows(len: usize, columns: usize) -> Result<usize, EmbossError> {
    if len == 0 {
        Err(EmbossError::Empty)
    } else if columns == 0 || !len.is_multiple_of(columns) {
        Err(EmbossError::InvalidGeometry)
    } else {
        Ok(len / columns)
    }
}

fn replicated(
    samples: &[f32],
    columns: usize,
    rows: usize,
    row: usize,
    column: usize,
    offset_row: i32,
    offset_column: i32,
) -> f64 {
    let source_row = clamped_index(row, offset_row, rows);
    let source_column = clamped_index(column, offset_column, columns);
    f64::from(samples[source_row * columns + source_column])
}

fn clamped_index(index: usize, offset: i32, limit: usize) -> usize {
    let shifted = i64::from(offset) + i64::try_from(index).unwrap_or(i64::MAX);
    if shifted <= 0 {
        0
    } else {
        usize::try_from(shifted).unwrap_or(limit - 1).min(limit - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::{emboss_plane, EmbossError};

    #[test]
    fn kernel_leaves_a_constant_plane_unchanged() {
        let plane = [4.0_f32; 4];
        assert_eq!(emboss_plane(&plane, 2).expect("emboss"), plane);
    }

    #[test]
    fn ramp_matches_the_hand_computed_correlation() {
        let plane = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let embossed = emboss_plane(&plane, 3).expect("emboss");
        assert_eq!(embossed[0], 13.0);
        assert_eq!(embossed[1], 17.0);
        assert_eq!(embossed[4], 29.0);
        assert_eq!(embossed[5], 27.0);
    }

    #[test]
    fn empty_untiled_and_non_finite_planes_are_rejected() {
        assert_eq!(emboss_plane(&[], 1).expect_err("empty"), EmbossError::Empty);
        assert_eq!(
            emboss_plane(&[1.0, 2.0, 3.0], 2).expect_err("columns"),
            EmbossError::InvalidGeometry
        );
        assert_eq!(
            emboss_plane(&[1.0, f32::NAN], 2).expect_err("nan"),
            EmbossError::NonFinite
        );
    }
}
