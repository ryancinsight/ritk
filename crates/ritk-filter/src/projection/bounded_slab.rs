//! Inclusive voxel slab over one axis of a scalar volume.
//!
//! The request names a closed index range. It does not take a physical
//! thickness: a millimetre thickness is a length, and this reduction does
//! not invent one. There is no clock, so no horae instant is involved.
//! Padding samples are omitted. A line with no remaining sample is NaN.

use eunomia::FloatElement;
use ritk_statistics::population::IntensityPopulation;

/// Reduction applied to the admitted samples of one slab line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabReduction {
    /// Greatest admitted sample.
    Maximum,
    /// Least admitted sample.
    Minimum,
    /// Arithmetic mean of the admitted samples.
    Average,
}

/// Closed index range along one spatial axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InclusiveRange {
    /// Axis 0, 1, or 2.
    axis: usize,
    /// First included index.
    start: usize,
    /// Last included index.
    end: usize,
}

impl InclusiveRange {
    /// A range `start..=end` on `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`InclusiveSlabError::InvalidAxis`] when `axis` is outside
    /// `0..=2`, and [`InclusiveSlabError::InvertedRange`] when `end < start`.
    pub const fn new(axis: usize, start: usize, end: usize) -> Result<Self, InclusiveSlabError> {
        if axis > 2 {
            return Err(InclusiveSlabError::InvalidAxis { axis });
        }
        if end < start {
            return Err(InclusiveSlabError::InvertedRange { axis, start, end });
        }
        Ok(Self { axis, start, end })
    }

    /// Axis being reduced.
    #[must_use]
    pub const fn axis(self) -> usize {
        self.axis
    }

    /// First included index.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    /// Last included index.
    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }
}

/// Why a bounded slab could not be projected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum InclusiveSlabError {
    /// The axis is outside `0..=2`.
    #[error("slab axis {axis} is outside 0..=2")]
    InvalidAxis {
        /// Requested axis.
        axis: usize,
    },
    /// The last index precedes the first.
    #[error("slab range {start}..={end} on axis {axis} is inverted")]
    InvertedRange {
        /// Axis.
        axis: usize,
        /// First index.
        start: usize,
        /// Last index.
        end: usize,
    },
    /// The range leaves its axis.
    #[error("slab range {start}..={end} leaves axis {axis} extent {extent}")]
    RangeOutOfBounds {
        /// First index.
        start: usize,
        /// Last index.
        end: usize,
        /// Axis.
        axis: usize,
        /// Axis length.
        extent: usize,
    },
    /// The payload length does not match the shape.
    #[error("slab payload length {actual} does not match {expected}")]
    MalformedPayload {
        /// Declared sample count.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// The output plane does not fit in `usize`.
    #[error("slab output dimensions {dimensions:?} overflow")]
    OutputTooLarge {
        /// Width and height.
        dimensions: [usize; 2],
    },
}

/// Project `samples` over `range`, skipping voxels for which `is_padding` is true.
///
/// `samples` is row-major `[depth, row, column]` with one channel. The output
/// is row-major `[height, width]`: axis 0 yields `[columns, rows]`, axis 1
/// yields `[columns, depth]`, and axis 2 yields `[rows, depth]`.
///
/// # Errors
///
/// Returns [`InclusiveSlabError`] when the shape, channel count, range, or
/// payload is not a scalar slab.
pub fn project_inclusive_slab(
    samples: &[f32],
    shape: [usize; 3],
    range: InclusiveRange,
    mut is_padding: impl FnMut([usize; 3]) -> bool,
    statistic: SlabReduction,
) -> Result<Vec<f32>, InclusiveSlabError> {
    let [depth, rows, columns] = shape;
    if depth == 0 || rows == 0 || columns == 0 {
        return Err(InclusiveSlabError::MalformedPayload {
            expected: 0,
            actual: samples.len(),
        });
    }
    let extent = match range.axis() {
        0 => depth,
        1 => rows,
        _ => columns,
    };
    if range.end() >= extent {
        return Err(InclusiveSlabError::RangeOutOfBounds {
            start: range.start(),
            end: range.end(),
            axis: range.axis(),
            extent,
        });
    }
    let expected = depth
        .checked_mul(rows)
        .and_then(|plane| plane.checked_mul(columns))
        .ok_or(InclusiveSlabError::MalformedPayload {
            expected: 0,
            actual: samples.len(),
        })?;
    if samples.len() != expected {
        return Err(InclusiveSlabError::MalformedPayload {
            expected,
            actual: samples.len(),
        });
    }
    let dimensions = output_dimensions(shape, range.axis());
    let output_len = dimensions[0]
        .checked_mul(dimensions[1])
        .ok_or(InclusiveSlabError::OutputTooLarge { dimensions })?;
    let mut output = Vec::with_capacity(output_len);
    let [width, height] = dimensions;
    for row in 0..height {
        for column in 0..width {
            let mut population = IntensityPopulation::default();
            for source_index in range.start()..=range.end() {
                let voxel = source_voxel(range.axis(), row, column, source_index);
                if is_padding(voxel) {
                    continue;
                }
                population.push(sample_at(samples, shape, voxel));
            }
            output.push(finish(population, statistic));
        }
    }
    Ok(output)
}

fn output_dimensions(shape: [usize; 3], axis: usize) -> [usize; 2] {
    match axis {
        0 => [shape[2], shape[1]],
        1 => [shape[2], shape[0]],
        _ => [shape[1], shape[0]],
    }
}

fn source_voxel(axis: usize, row: usize, column: usize, source_index: usize) -> [usize; 3] {
    match axis {
        0 => [source_index, row, column],
        1 => [row, source_index, column],
        _ => [row, column, source_index],
    }
}

fn sample_at(samples: &[f32], shape: [usize; 3], [depth, row, column]: [usize; 3]) -> f32 {
    let [_, rows, columns] = shape;
    samples[(depth * rows + row) * columns + column]
}

fn finish(population: IntensityPopulation, statistic: SlabReduction) -> f32 {
    let Some(summary) = population.summary().filter(|summary| summary.count > 0) else {
        return f32::NAN;
    };
    match statistic {
        SlabReduction::Maximum => summary.max,
        SlabReduction::Minimum => summary.min,
        SlabReduction::Average => {
            if summary.mean.is_finite() {
                f32::from_f64(summary.mean)
            } else {
                f32::NAN
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{project_inclusive_slab, InclusiveRange, SlabReduction};

    fn volume() -> Vec<f32> {
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    }

    #[test]
    fn depth_slab_matches_the_hand_computed_reductions() {
        let shape = [3, 1, 2];
        let range = InclusiveRange::new(0, 0, 2).expect("range");
        let maximum =
            project_inclusive_slab(&volume(), shape, range, |_| false, SlabReduction::Maximum)
                .expect("mip");
        let minimum =
            project_inclusive_slab(&volume(), shape, range, |_| false, SlabReduction::Minimum)
                .expect("minip");
        let average =
            project_inclusive_slab(&volume(), shape, range, |_| false, SlabReduction::Average)
                .expect("average");
        assert_eq!(maximum, [5.0, 6.0]);
        assert_eq!(minimum, [1.0, 2.0]);
        assert_eq!(average, [3.0, 4.0]);
    }

    #[test]
    fn padding_is_omitted_and_an_all_padding_line_is_nan() {
        let shape = [3, 1, 2];
        let range = InclusiveRange::new(0, 0, 2).expect("range");
        let average = project_inclusive_slab(
            &volume(),
            shape,
            range,
            |voxel| voxel == [1, 0, 0],
            SlabReduction::Average,
        )
        .expect("average");
        assert_eq!(average[0], 3.0);
        let empty =
            project_inclusive_slab(&volume(), shape, range, |_| true, SlabReduction::Maximum)
                .expect("empty");
        assert!(empty[0].is_nan());
        assert!(empty[1].is_nan());
    }
}
