//! `dim_info` and slice timing on the grid being written.
//!
//! Both fields name voxel axes of the grid they were read with: `dim_info`
//! packs the frequency, phase and slice axes, and `slice_start`/`slice_end`
//! are indices along the slice axis (`nifti1.h`, "MRI-SPECIFIC SPATIAL AND
//! TEMPORAL INFORMATION"). When a grid is resampled, cropped or reoriented,
//! the axes and indices they name may no longer exist, so the writer carries
//! them through the correspondence between the two grids:
//!
//! - The written voxel index maps to a continuous source voxel index through
//!   the two grids' index-to-world transforms (`S⁻¹ W`, by Gaia's
//!   `index_to_world` and `world_to_index`).
//! - A source axis named in `dim_info` becomes the written axis that advances
//!   along it alone (an axis permutation or flip); an axis with no such
//!   counterpart, as after an oblique resample, becomes `0` (unknown).
//! - Slice timing is kept only when every written slice along the slice axis
//!   lies on one source slice plane: unit step (unchanged spacing) and an
//!   integral index offset. A crop or pad shifts `slice_start`/`slice_end`, a
//!   flip reverses them and swaps the increasing and decreasing slice codes,
//!   and a timed slice that is no longer written, a changed spacing, or a
//!   sub-slice translation clears all four slice-timing fields. An edited
//!   `dim_info` naming a different written slice axis also clears unedited
//!   timing, because it no longer describes the indicated slices.
//! - A grid that equals the source grid keeps both fields exactly as read.
//! - Fields the caller changed from what was read, and the fields of new
//!   metadata, describe the written grid: they are checked against it, not
//!   carried.
//!
//! `cal_min`/`cal_max` are a display window in calibrated intensity units and
//! name no axis, so they are written as given on any grid.

use super::{GeometryReading, GridGeometry, NiftiAnnotations, NiftiDimInfo, NiftiSliceTiming};
use crate::header::NiftiHeader;
use anyhow::{bail, Result};
use ritk_spatial::{CartesianGridGeometry, CoordinateMap, Direction, Point, Spacing};

/// Index-space tolerance for a unit step or an integral offset.
const TOLERANCE: f64 = 1e-6;

/// The annotations to write for `metadata` read from `source` (if any) onto
/// `written`, a grid of NIfTI extents `[nx, ny, nz]`.
pub(crate) fn fit_annotations(
    annotations: NiftiAnnotations,
    source: Option<&NiftiHeader>,
    geometry: &GridGeometry,
    reading: GeometryReading,
    extents: [usize; 3],
) -> Result<NiftiAnnotations> {
    let Some(source) = source else {
        check_slice_timing(&annotations, extents)?;
        return Ok(annotations);
    };
    let read = source.annotations;
    let timing_edited = !same_timing(annotations.slice_timing, read.slice_timing);
    let edited = annotations.dim_info != read.dim_info || timing_edited;
    let map = super::build::source_grid(source, reading)
        .ok()
        .and_then(|grid| IndexMap::new(&grid, geometry));
    let unchanged = source.grid_xyz() == extents && map.as_ref().is_some_and(IndexMap::is_identity);
    let mut fitted = annotations;
    let carried_info = if unchanged {
        read.dim_info
    } else {
        carry_dim_info(read.dim_info, map.as_ref())
    };
    if annotations.dim_info == read.dim_info {
        fitted.dim_info = carried_info;
    }
    if !timing_edited {
        if fitted.dim_info.slice() != carried_info.slice() {
            // The caller selected another axis, so acquisition timing from
            // the original slice planes cannot describe the new slice axis.
            fitted.slice_timing = NiftiSliceTiming::default();
        } else if !unchanged {
            fitted.slice_timing = map
                .as_ref()
                .and_then(|map| carry_slice_timing(&read, map, source.grid_xyz(), extents))
                .unwrap_or_default();
        }
    }
    if edited {
        check_slice_timing(&fitted, extents)?;
    }
    Ok(fitted)
}

// Float PartialEq cannot distinguish an unchanged NaN from an edit. Use
// exact bits so untouched source timing is still carried or cleared.
fn same_timing(a: NiftiSliceTiming, b: NiftiSliceTiming) -> bool {
    a.code == b.code
        && a.start == b.start
        && a.end == b.end
        && a.duration.to_bits() == b.duration.to_bits()
}

/// The affine map from written NIfTI voxel indices `[i, j, k]` to continuous
/// source voxel indices.
struct IndexMap {
    /// `linear[s][w]`: the source index `s` advanced by one written step `w`.
    linear: [[f64; 3]; 3],
    /// The source index of written voxel `[0, 0, 0]`.
    offset: [f64; 3],
}

impl IndexMap {
    /// `S⁻¹ W` for internal `[depth, row, col]` grids, reordered to NIfTI's
    /// `[i, j, k] = [col, row, depth]`.
    fn new(
        source: &crate::spatial::InternalSpatialMetadata,
        written: &GridGeometry,
    ) -> Option<Self> {
        let cartesian = CoordinateMap::Cartesian;
        let source = CartesianGridGeometry::new(
            &source.origin,
            &source.spacing,
            &source.direction,
            &cartesian,
        )
        .ok()?;
        let written = CartesianGridGeometry::new(
            &Point::new(written.origin),
            &Spacing::try_new(written.spacing).ok()?,
            &Direction::from_row_major(written.direction),
            &cartesian,
        )
        .ok()?;
        let source_index = |tensor_index| {
            let point = written.point(ritk_spatial::ContinuousIndex::new(tensor_index));
            source.index(&point).to_innermost_first().to_array()
        };
        let offset = source_index([0.0; 3]);
        let mut linear = [[0.0; 3]; 3];
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[2 - axis] = 1.0;
            let step = source_index(unit);
            for (row, (&to, &from)) in linear.iter_mut().zip(step.iter().zip(&offset)) {
                row[axis] = to - from;
            }
        }
        Some(Self { linear, offset })
    }

    fn is_identity(&self) -> bool {
        self.offset.iter().all(|value| value.abs() <= TOLERANCE)
            && (0..3).all(|s| {
                (0..3).all(|w| (self.linear[s][w] - f64::from(u8::from(s == w))).abs() <= TOLERANCE)
            })
    }

    /// The written axis that advances along source axis `source_axis` and no
    /// other, with the source step one written step takes.
    fn counterpart(&self, source_axis: usize) -> Option<(usize, f64)> {
        let significant = |value: f64| value.abs() > TOLERANCE;
        let row = self.linear[source_axis];
        let mut axes = (0..3).filter(|&axis| significant(row[axis]));
        let axis = axes.next()?;
        let alone = axes.next().is_none()
            && (0..3).all(|other| other == source_axis || !significant(self.linear[other][axis]));
        alone.then_some((axis, row[axis]))
    }
}

/// Renames each axis `dim_info` names to its written counterpart, keeping
/// the unused high bits.
fn carry_dim_info(info: NiftiDimInfo, map: Option<&IndexMap>) -> NiftiDimInfo {
    let carry = |axis: Option<u8>| {
        axis.zip(map)
            .and_then(|(axis, map)| map.counterpart(usize::from(axis) - 1))
            .and_then(|(written, _)| u8::try_from(written + 1).ok())
            .unwrap_or(0)
    };
    let packed = NiftiDimInfo::new(
        carry(info.frequency()),
        carry(info.phase()),
        carry(info.slice()),
    );
    NiftiDimInfo((info.0 & 0xC0) | packed.0)
}

/// Slice timing re-indexed onto the written slice axis, or `None` when a
/// written slice no longer lies on one source slice.
fn carry_slice_timing(
    read: &NiftiAnnotations,
    map: &IndexMap,
    source_extents: [usize; 3],
    written_extents: [usize; 3],
) -> Option<NiftiSliceTiming> {
    let timing = read.slice_timing;
    if timing == NiftiSliceTiming::default() {
        return Some(timing);
    }
    let axis = usize::from(read.dim_info.slice()?) - 1;
    let (written_axis, step) = map.counterpart(axis)?;
    let sign: i64 = if (step - 1.0).abs() <= TOLERANCE {
        1
    } else if (step + 1.0).abs() <= TOLERANCE {
        -1
    } else {
        return None;
    };
    let offset = map.offset[axis];
    let rounded = offset.round();
    if !offset.is_finite()
        || (offset - rounded).abs() > TOLERANCE
        || rounded < i64::MIN as f64
        || rounded >= -(i64::MIN as f64)
    {
        return None;
    }
    // Source slice m = sign * n + offset for written slice n.
    let offset = rounded as i64;
    let source_last = i64::try_from(source_extents[axis]).ok()?.checked_sub(1)?;
    let written_last = i64::try_from(written_extents[written_axis])
        .ok()?
        .checked_sub(1)?;
    let source_end = effective_end(timing, source_last);
    if timing.start < 0 || timing.start > source_end || source_end > source_last {
        return None;
    }
    let transform = |source: i64| source.checked_sub(offset)?.checked_mul(sign);
    let first = transform(timing.start)?;
    let last = transform(source_end)?;
    let (start, end) = (first.min(last), first.max(last));
    if start < 0 || end > written_last || (end == 0 && written_last != 0) {
        // A lone timed slice at index zero cannot be encoded when other
        // slices exist: the zero end sentinel denotes the last slice.
        return None;
    }
    let code = if sign < 0 {
        reversed_order(timing.code)?
    } else {
        timing.code
    };
    // Keep NiBabel's `slice_end = 0` ("the last slice") when it still holds.
    let end = if timing.end == 0 && end == written_last {
        0
    } else {
        end
    };
    Some(NiftiSliceTiming {
        code,
        start,
        end,
        ..timing
    })
}

/// `slice_end`, where `0` means the last slice as in NiBabel's
/// `Nifti1Header.get_slice_times`.
const fn effective_end(timing: NiftiSliceTiming, last: i64) -> i64 {
    if timing.end == 0 {
        last
    } else {
        timing.end
    }
}

/// The `NIFTI_SLICE_*` code of the same acquisition read along the reversed
/// slice axis: `SEQ_INC`↔`SEQ_DEC`, `ALT_INC`↔`ALT_DEC`, `ALT_INC2`↔`ALT_DEC2`.
const fn reversed_order(code: i32) -> Option<i32> {
    match code {
        0 => Some(0),
        1 | 3 | 5 => Some(code + 1),
        2 | 4 | 6 => Some(code - 1),
        _ => None,
    }
}

/// Rejects slice timing whose timed slices are not slices of the written
/// slice axis.
fn check_slice_timing(annotations: &NiftiAnnotations, extents: [usize; 3]) -> Result<()> {
    let timing = annotations.slice_timing;
    let Some(axis) = annotations.dim_info.slice() else {
        return Ok(());
    };
    if timing == NiftiSliceTiming::default() {
        return Ok(());
    }
    let count = extents[usize::from(axis) - 1];
    let last = i64::try_from(count)? - 1;
    let end = effective_end(timing, last);
    if timing.start < 0 || timing.start > end || end > last {
        bail!(
            "NIfTI slice timing names slices {}..={end}, but slice axis {axis} has {count} slices",
            timing.start
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "acquisition_tests.rs"]
mod tests;
