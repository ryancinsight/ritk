//! Run-length scans of label voxels.
//!
//! A run is a maximal range of consecutive voxels along the fastest axis of a
//! row-major buffer whose values share one key. The label statistics fold
//! runs rather than voxels: intensity statistics sum a contiguous slice per
//! run, and shape statistics answer neighbour queries with interval
//! arithmetic on the runs of each row. ITK's label map stores its objects as
//! the same runs (`itk::LabelObjectLine`), so `ritk_segmentation::LabelMap`
//! hands its lines to these kernels as flat ranges without painting a grid.

use std::convert::Infallible;
use std::ops::Range;

/// Visit the maximal runs of equal `key(value)` in `row`, in order, as ranges
/// into `row`, stopping at the first error `emit` returns.
///
/// # Errors
///
/// Returns the first error `emit` returns.
pub fn try_for_each_run<K, E>(
    row: &[f32],
    key: impl Fn(f32) -> K,
    mut emit: impl FnMut(Range<usize>, K) -> Result<(), E>,
) -> Result<(), E>
where
    K: PartialEq,
{
    let mut start = 0;
    while let Some(&value) = row.get(start) {
        let run_key = key(value);
        let mut end = start + 1;
        while row.get(end).is_some_and(|&next| key(next) == run_key) {
            end += 1;
        }
        emit(start..end, run_key)?;
        start = end;
    }
    Ok(())
}

/// The label a voxel value carries in the label statistics: `value as u32`,
/// so fractions truncate and NaN or negative values read as background 0.
pub(crate) fn label_key(value: f32) -> u32 {
    value as u32
}

/// Visit the runs of non-zero labels in `labels`, a row-major buffer split
/// into rows of `row_length` (the whole buffer when 0), as flat ranges.
pub(crate) fn for_each_label_run(
    labels: &[f32],
    row_length: usize,
    base: usize,
    mut emit: impl FnMut(Range<usize>, u32),
) {
    let row_length = if row_length == 0 {
        labels.len().max(1)
    } else {
        row_length
    };
    for (row_index, row) in labels.chunks(row_length).enumerate() {
        let offset = base + row_index * row_length;
        let Ok(()) = try_for_each_run(row, label_key, |run, label| {
            if label != 0 {
                emit(run.start + offset..run.end + offset, label);
            }
            Ok::<(), Infallible>(())
        });
    }
}

#[cfg(test)]
#[path = "tests_runs.rs"]
mod tests;
