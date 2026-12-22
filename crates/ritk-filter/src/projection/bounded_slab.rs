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
    is_padding: impl FnMut([usize; 3]) -> bool,
    statistic: SlabReduction,
) -> Result<Vec<f32>, InclusiveSlabError> {
    let mut output = Vec::new();
    project_inclusive_slab_into(samples, shape, range, is_padding, statistic, &mut output)?;
    Ok(output)
}

/// Project into caller-owned storage using the same reduction as
/// [`project_inclusive_slab`]. Retains the output allocation when capacity is
/// sufficient. Invalid input leaves the previous output unchanged.
///
/// # Errors
/// Returns [`InclusiveSlabError`] for the same invalid inputs as the owned API.
pub fn project_inclusive_slab_into(
    samples: &[f32],
    shape: [usize; 3],
    range: InclusiveRange,
    mut is_padding: impl FnMut([usize; 3]) -> bool,
    statistic: SlabReduction,
    output: &mut Vec<f32>,
) -> Result<(), InclusiveSlabError> {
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
    output.clear();
    output.reserve_exact(output_len);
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
    Ok(())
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
    use super::{
        project_inclusive_slab, project_inclusive_slab_into, InclusiveRange, SlabReduction,
    };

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
    #[test]
    fn reusable_slab_output_matches_owned_and_retains_capacity() {
        let shape = [4, 3, 2];
        let mut samples: Vec<f32> = (0..24).map(|i| i as f32 - 10.0).collect();
        samples[0] = f32::NAN;
        samples[1] = f32::INFINITY;
        let mut output = Vec::with_capacity(12);
        let ptr = output.as_ptr();
        let capacity = output.capacity();
        for (axis, extent) in shape.into_iter().enumerate() {
            let range = InclusiveRange::new(axis, 0, extent - 1).expect("range");
            for statistic in [
                SlabReduction::Maximum,
                SlabReduction::Minimum,
                SlabReduction::Average,
            ] {
                let padding = |voxel: [usize; 3]| voxel[1] == 1;
                let expected = project_inclusive_slab(&samples, shape, range, padding, statistic)
                    .expect("owned");
                project_inclusive_slab_into(
                    &samples,
                    shape,
                    range,
                    padding,
                    statistic,
                    &mut output,
                )
                .expect("reused");
                assert_eq!(output.len(), expected.len());
                assert!(output
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!(output.as_ptr(), ptr);
                assert_eq!(output.capacity(), capacity);
            }
        }
        let before: Vec<_> = output.iter().map(|x| x.to_bits()).collect();
        let range = InclusiveRange::new(0, 0, 4).expect("range");
        assert!(project_inclusive_slab_into(
            &samples,
            shape,
            range,
            |_| false,
            SlabReduction::Average,
            &mut output,
        )
        .is_err());
        assert_eq!(
            output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            before
        );
        assert_eq!(output.as_ptr(), ptr);
    }

    #[test]
    #[ignore = "explicit same-runner release allocation and timing comparison"]
    fn reusable_slab_output_release_comparison() {
        use std::hint::black_box;
        use std::time::Instant;

        let shape = [32, 512, 512];
        let samples: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| (i % 997) as f32 - 498.0)
            .collect();
        let range = InclusiveRange::new(0, 0, shape[0] - 1).expect("range");
        let reduction = SlabReduction::Average;
        let mut old = Vec::with_capacity(512 * 512);
        let mut new = Vec::with_capacity(512 * 512);
        let ptr = new.as_ptr();
        let mut old_times = Vec::new();
        let mut new_times = Vec::new();
        for pair in 0..12 {
            for reused in [pair % 2 == 1, pair % 2 == 0] {
                let start = Instant::now();
                if reused {
                    project_inclusive_slab_into(
                        black_box(&samples),
                        shape,
                        range,
                        |_| false,
                        reduction,
                        &mut new,
                    )
                    .expect("reused");
                } else {
                    let temporary = project_inclusive_slab(
                        black_box(&samples),
                        shape,
                        range,
                        |_| false,
                        reduction,
                    )
                    .expect("owned");
                    old.clear();
                    old.extend_from_slice(&temporary);
                }
                let elapsed = start.elapsed().as_nanos();
                if pair > 0 {
                    if reused {
                        new_times.push(elapsed);
                    } else {
                        old_times.push(elapsed);
                    }
                }
            }
            assert_eq!(old, new);
            assert_eq!(new.as_ptr(), ptr);
        }
        old_times.sort_unstable();
        new_times.sort_unstable();
        let report = format!(
            "slab_output,512x512,owned_copy_ns={},reused_ns={},temporary_bytes={}\n",
            old_times[5],
            new_times[5],
            512 * 512 * std::mem::size_of::<f32>()
        );
        let report_path = std::env::var_os("RITK_SLAB_OUTPUT_REPORT").expect("report path");
        std::fs::write(report_path, report).expect("write timing report");
    }
}
