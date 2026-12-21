//! `dim_info` and slice timing carried onto flipped, permuted, cropped,
//! resampled and translated grids.
//!
//! The source is the fixture header: a 2×3×4 grid with `dim_info` 0x39
//! (frequency i, phase j, slice k) and `ALT_INC` timing of slices 1..=2.

use super::super::build::source_grid;
use super::super::{build_header, GeometryReading, GridGeometry, HeaderShape, NiftiMetadata};
use crate::header::{HeaderAxis, HeaderDims, NiftiDatatype, NiftiHeader};
use crate::metadata::{NiftiDimInfo, NiftiSliceTiming};
use crate::test_fixture::{float_document, Fixture};
use anyhow::Result;

const ALT_INC: i32 = 3;
const ALT_DEC: i32 = 4;

/// Fixture metadata with `slice_start` and `slice_end` patched (NIfTI-1).
fn source(start: i16, end: i16) -> NiftiMetadata {
    let mut bytes = float_document(&Fixture::new(1), 24);
    bytes[74..76].copy_from_slice(&start.to_le_bytes());
    bytes[120..122].copy_from_slice(&end.to_le_bytes());
    NiftiHeader::parse(&bytes)
        .expect("fixture header")
        .into_metadata()
}

fn source_geometry(metadata: &NiftiMetadata) -> GridGeometry {
    let source = metadata.source().expect("read metadata");
    GridGeometry::from(&source_grid(source, GeometryReading::Precise).expect("fixture grid"))
}

/// Internal column `axis` (0 depth = k, 2 col = i) of the direction.
fn column(grid: &GridGeometry, axis: usize) -> [f64; 3] {
    [0, 3, 6].map(|row| grid.direction[row + axis])
}

fn advance(grid: &mut GridGeometry, axis: usize, voxels: f64) {
    let step = column(grid, axis);
    for (origin, unit) in grid.origin.iter_mut().zip(step) {
        *origin += voxels * grid.spacing[axis] * unit;
    }
}

/// Writes `metadata` onto `grid` with NIfTI extents `[nx, ny, nz]`.
fn write(
    metadata: &NiftiMetadata,
    grid: &GridGeometry,
    [nx, ny, nz]: [usize; 3],
) -> Result<NiftiHeader> {
    build_header(
        HeaderShape {
            dims: HeaderDims { nx, ny, nz },
            volumes: 1,
            axis: HeaderAxis::Volume,
            datatype: NiftiDatatype::Float32,
        },
        grid,
        metadata,
        GeometryReading::Precise,
    )
}

fn timing(code: i32, start: i64, end: i64) -> NiftiSliceTiming {
    NiftiSliceTiming {
        code,
        start,
        end,
        duration: 0.0625,
    }
}

#[test]
fn an_unchanged_grid_keeps_both_fields_as_read() -> Result<()> {
    let metadata = source(1, 2);
    let header = write(&metadata, &source_geometry(&metadata), [2, 3, 4])?;
    assert_eq!(header.annotations, metadata.annotations);
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 1, 2));
    Ok(())
}

#[test]
fn a_flipped_slice_axis_reverses_the_timed_range_and_the_order() -> Result<()> {
    let metadata = source(0, 2);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 3.0);
    for row in [0, 3, 6] {
        grid.direction[row] = -grid.direction[row];
    }
    let header = write(&metadata, &grid, [2, 3, 4])?;
    // Source slices 0..=2 of 4 are written slices 3..=1, timed in reverse.
    assert_eq!(header.annotations.slice_timing, timing(ALT_DEC, 1, 3));
    assert_eq!(header.annotations.dim_info, NiftiDimInfo(0x39));
    Ok(())
}

#[test]
fn a_crop_along_the_slice_axis_shifts_the_range_or_clears_it() -> Result<()> {
    let metadata = source(1, 2);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 1.0);
    let header = write(&metadata, &grid, [2, 3, 3])?;
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 0, 1));

    // Keeping source slices 0..=1 drops timed slice 2.
    let header = write(&metadata, &source_geometry(&metadata), [2, 3, 2])?;
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
    assert_eq!(header.annotations.dim_info, NiftiDimInfo(0x39));
    Ok(())
}

#[test]
fn a_last_slice_end_of_zero_survives_a_crop_that_keeps_it() -> Result<()> {
    // NiBabel reads `slice_end = 0` as the last slice: 1..=3 here.
    let metadata = source(1, 0);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 1.0);
    let header = write(&metadata, &grid, [2, 3, 3])?;
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 0, 0));
    Ok(())
}

#[test]
fn a_single_timed_slice_at_zero_is_only_kept_on_a_single_slice_grid() -> Result<()> {
    let metadata = source(1, 1);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 1.0);

    // The source's sole timed slice becomes index zero of three. Encoding
    // slice_end = 0 would incorrectly time all three slices in NiBabel.
    let header = write(&metadata, &grid, [2, 3, 3])?;
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
    assert_eq!(header.annotations.dim_info, NiftiDimInfo(0x39));

    // On a one-slice grid the zero sentinel denotes precisely that slice.
    let header = write(&metadata, &grid, [2, 3, 1])?;
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 0, 0));
    Ok(())
}

#[test]
fn a_permutation_renames_every_axis() -> Result<()> {
    let metadata = source(1, 2);
    let source_grid = source_geometry(&metadata);
    let mut grid = source_grid;
    // Swap internal depth (k) and col (i): written i is source k.
    grid.spacing.swap(0, 2);
    for row in [0, 3, 6] {
        grid.direction.swap(row, row + 2);
    }
    let header = write(&metadata, &grid, [4, 3, 2])?;
    assert_eq!(header.annotations.dim_info, NiftiDimInfo::new(3, 2, 1));
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 1, 2));
    Ok(())
}

#[test]
fn a_new_slice_spacing_or_a_sub_slice_shift_clears_the_timing() -> Result<()> {
    let metadata = source(1, 2);
    let mut resampled = source_geometry(&metadata);
    resampled.spacing[0] *= 2.0;
    let mut shifted = source_geometry(&metadata);
    advance(&mut shifted, 0, 0.5);
    for (grid, extents) in [(resampled, [2, 3, 2]), (shifted, [2, 3, 4])] {
        let header = write(&metadata, &grid, extents)?;
        assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
        assert_eq!(header.annotations.dim_info, NiftiDimInfo(0x39));
        assert_eq!(
            (header.annotations.cal_min, header.annotations.cal_max),
            (-100.0, 900.0),
            "the display window names no axis"
        );
    }
    Ok(())
}

#[test]
fn an_oblique_resample_forgets_the_mixed_axes() -> Result<()> {
    let metadata = source(1, 2);
    let mut grid = source_geometry(&metadata);
    // Turn the i and k columns 30 degrees about j.
    let (sin, cos) = 30_f64.to_radians().sin_cos();
    let [k, i] = [column(&grid, 0), column(&grid, 2)];
    for (row, offset) in [0, 3, 6].into_iter().enumerate() {
        grid.direction[offset] = cos * k[row] + sin * i[row];
        grid.direction[offset + 2] = -sin * k[row] + cos * i[row];
    }
    let header = write(&metadata, &grid, [2, 3, 4])?;
    assert_eq!(header.annotations.dim_info, NiftiDimInfo::new(0, 2, 0));
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
    Ok(())
}

#[test]
fn edited_or_new_slice_timing_describes_the_written_grid_and_is_checked() -> Result<()> {
    let mut metadata = source(1, 2);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 0.5);
    metadata.annotations.slice_timing = timing(ALT_INC, 0, 3);
    let header = write(&metadata, &grid, [2, 3, 4])?;
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 0, 3));

    let error = write(&metadata, &grid, [2, 3, 3]).expect_err("slice 3 of 3");
    assert!(format!("{error:#}").contains("slices 0..=3"), "{error:#}");

    let mut new = NiftiMetadata::default();
    new.annotations.dim_info = NiftiDimInfo::new(1, 2, 3);
    new.annotations.slice_timing = timing(ALT_INC, 2, 1);
    assert!(write(&new, &grid, [2, 3, 4]).is_err(), "start after end");
    Ok(())
}

#[test]
fn edited_slice_axis_clears_inherited_timing_on_permuted_grid() -> Result<()> {
    let mut metadata = source(1, 2);
    let mut grid = source_geometry(&metadata);
    // Written i is source k; written k is source i.
    grid.spacing.swap(0, 2);
    for row in [0, 3, 6] {
        grid.direction.swap(row, row + 2);
    }
    // The natural slice axis would now be i. Choosing j has enough slices
    // for 1..=2, but those are not the acquired slice planes.
    metadata.annotations.dim_info = NiftiDimInfo::new(3, 1, 2);
    let header = write(&metadata, &grid, [4, 3, 2])?;
    assert_eq!(header.annotations.dim_info, metadata.annotations.dim_info);
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());

    // Choosing k would previously fail validation (slice 2 of 2).
    // Change the packed raw field but retain its original slice bits.
    metadata.annotations.dim_info = NiftiDimInfo::new(2, 1, 3);
    let header = write(&metadata, &grid, [4, 3, 2])?;
    assert_eq!(header.annotations.dim_info, metadata.annotations.dim_info);
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());

    // Explicitly selecting the physical counterpart preserves the timing.
    metadata.annotations.dim_info = NiftiDimInfo::new(3, 2, 1);
    let header = write(&metadata, &grid, [4, 3, 2])?;
    assert_eq!(header.annotations.dim_info, metadata.annotations.dim_info);
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 1, 2));
    Ok(())
}

#[test]
fn edited_slice_axis_clears_inherited_timing_even_on_unchanged_grid() -> Result<()> {
    let mut metadata = source(1, 2);
    let grid = source_geometry(&metadata);
    for slice in [0, 1, 2] {
        metadata.annotations.dim_info = NiftiDimInfo::new(0, 0, slice);
        let header = write(&metadata, &grid, [2, 3, 4])?;
        assert_eq!(header.annotations.dim_info, metadata.annotations.dim_info);
        assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
    }

    // An unrelated dim_info edit must not clear timing.
    metadata.annotations.dim_info = NiftiDimInfo(0xF0);
    let header = write(&metadata, &grid, [2, 3, 4])?;
    assert_eq!(header.annotations.dim_info, NiftiDimInfo(0xF0));
    assert_eq!(header.annotations.slice_timing, timing(ALT_INC, 1, 2));
    Ok(())
}

#[test]
fn explicitly_edited_timing_is_checked_on_the_edited_axis() -> Result<()> {
    let mut metadata = source(1, 2);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 0.5);
    metadata.annotations.dim_info = NiftiDimInfo::new(3, 2, 1);
    metadata.annotations.slice_timing = timing(ALT_DEC, 0, 1);
    let header = write(&metadata, &grid, [2, 3, 4])?;
    assert_eq!(header.annotations.slice_timing, timing(ALT_DEC, 0, 1));

    metadata.annotations.slice_timing = timing(ALT_DEC, 0, 2);
    let error = write(&metadata, &grid, [2, 3, 4]).expect_err("slice 2 of 2");
    assert!(format!("{error:#}").contains("slice axis 1 has 2 slices"));
    Ok(())
}

#[test]
fn inherited_nan_duration_is_not_mistaken_for_an_explicit_edit() -> Result<()> {
    let mut bytes = float_document(&Fixture::new(2), 24);
    bytes[208..216].copy_from_slice(&f64::NAN.to_le_bytes());
    let mut metadata = NiftiHeader::parse(&bytes)?.into_metadata();
    let grid = source_geometry(&metadata);
    let header = write(&metadata, &grid, [2, 3, 4])?;
    assert!(header.annotations.slice_timing.duration.is_nan());

    metadata.annotations.dim_info = NiftiDimInfo::new(3, 2, 1);
    let header = write(&metadata, &grid, [2, 3, 4])?;
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
    Ok(())
}

#[test]
fn malformed_source_slice_range_is_not_silently_repaired_on_a_new_grid() -> Result<()> {
    let metadata = source(2, 1);
    let mut grid = source_geometry(&metadata);
    advance(&mut grid, 0, 1.0);
    let header = write(&metadata, &grid, [2, 3, 3])?;
    assert_eq!(header.annotations.slice_timing, NiftiSliceTiming::default());
    Ok(())
}
