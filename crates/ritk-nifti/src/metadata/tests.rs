//! Header fields, extensions and ranks through the `f32` image readers and
//! writers (issues #1636, #1637, #1638).

use crate::header::NiftiHeader;
use crate::test_fixture::{float_document, Fixture};
use crate::{
    read_nifti, read_nifti_series, read_nifti_series_with_metadata, read_nifti_with_metadata,
    write_nifti, write_nifti_series_with_metadata, write_nifti_with_metadata, NiftiDocument,
    NiftiExtension, NiftiMetadata, NiftiRankError, NiftiVersion, SpatialFormRelation,
};
use aequitas::systems::si::quantities::Time;
use aequitas::systems::si::units::Second;
use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_spatial::{Direction, Point, Spacing};
use std::fs;
use std::path::Path;
use tempfile::tempdir;

mod stored;

fn voxels(dim: [i64; 8]) -> usize {
    let rank = dim[0] as usize;
    dim[1..=rank].iter().product::<i64>() as usize
}

/// Reads `source` with its metadata and writes it back through the image API.
fn image_round_trip(dir: &Path, source: &[u8]) -> Result<Vec<u8>> {
    let input = dir.join("in.nii");
    let output = dir.join("out.nii");
    fs::write(&input, source)?;
    let (images, metadata) = read_nifti_series_with_metadata(&input, &SequentialBackend)?;
    write_nifti_series_with_metadata(&output, &images, &metadata, &SequentialBackend)?;
    Ok(fs::read(output)?)
}

fn patch(mut bytes: Vec<u8>, offset: usize, value: &[u8]) -> Vec<u8> {
    bytes[offset..offset + value.len()].copy_from_slice(value);
    bytes
}

#[test]
fn image_round_trip_keeps_every_header_field_and_extension_bit_exact() -> Result<()> {
    let dir = tempdir()?;
    for version in [1, 2] {
        let fixture = Fixture::new(version);
        let source = float_document(&fixture, voxels(fixture.dim));
        assert_eq!(
            image_round_trip(dir.path(), &source)?,
            source,
            "NIfTI-{version}"
        );
    }
    Ok(())
}

#[test]
fn qform_codes_and_qform_only_files_are_preserved() -> Result<()> {
    let dir = tempdir()?;
    let fixture = Fixture::new(1);
    let source = float_document(&fixture, voxels(fixture.dim));
    // qform_code 2 (aligned) beside sform_code 2; then a qform-only file.
    let aligned = patch(source.clone(), 252, &2_i16.to_le_bytes());
    assert_eq!(image_round_trip(dir.path(), &aligned)?, aligned);
    let qform_only = patch(source, 254, &0_i16.to_le_bytes());
    let written = image_round_trip(dir.path(), &qform_only)?;
    assert_eq!(written, qform_only);
    let header = NiftiHeader::parse(&written)?;
    assert_eq!((header.qform_code, header.sform_code), (1, 0));
    Ok(())
}

#[test]
fn metre_units_of_an_unchanged_grid_are_written_back_as_read() -> Result<()> {
    let dir = tempdir()?;
    let fixture = Fixture::new(1);
    // xyzt_units 9: metres and seconds. The image reads in millimetres.
    let source = patch(float_document(&fixture, voxels(fixture.dim)), 123, &[9]);
    assert_eq!(image_round_trip(dir.path(), &source)?, source);
    Ok(())
}

#[test]
fn slice_timing_and_temporal_units_are_typed_times() -> Result<()> {
    let dir = tempdir()?;
    let fixture = Fixture::new(2);
    let path = dir.path().join("timing.nii");
    fs::write(&path, float_document(&fixture, voxels(fixture.dim)))?;
    let (_, metadata) = read_nifti_with_metadata(&path, &SequentialBackend)?;
    assert_eq!(metadata.version, NiftiVersion::Two);
    assert_eq!(
        metadata.slice_duration(),
        Some(Time::from_unit::<Second>(0.0625))
    );
    assert_eq!(metadata.time_step(), Some(Time::from_unit::<Second>(2.5)));
    assert_eq!(metadata.time_offset(), Some(Time::from_unit::<Second>(1.5)));
    assert_eq!(metadata.annotations.slice_timing.code, 3);
    assert_eq!(metadata.source_dimensions(), Some([3, 2, 3, 4, 1, 1, 1, 1]));
    Ok(())
}

#[test]
fn a_moved_grid_rebuilds_both_forms_and_keeps_the_rest() -> Result<()> {
    let dir = tempdir()?;
    let fixture = Fixture::new(1);
    let path = dir.path().join("moved.nii");
    fs::write(&path, float_document(&fixture, voxels(fixture.dim)))?;
    let (image, metadata) = read_nifti_with_metadata(&path, &SequentialBackend)?;
    let moved = ritk_image::Image::from_flat_on(
        image.data_slice().expect("contiguous").to_vec(),
        image.shape(),
        Point::new([1.0, 2.0, 3.0]),
        *image.spacing(),
        *image.direction(),
        &SequentialBackend,
    )?;
    let output = dir.path().join("out.nii");
    write_nifti_with_metadata(&output, &moved, &metadata, &SequentialBackend)?;
    let header = NiftiHeader::parse(&fs::read(&output)?)?;
    assert_eq!((header.qform_code, header.sform_code), (1, 2));
    // LPS (1, 2, 3) is RAS (-1, -2, 3), in both forms.
    assert_eq!(
        [header.srow_x[3], header.srow_y[3], header.srow_z[3]],
        [-1.0, -2.0, 3.0]
    );
    assert_eq!(
        [header.quatern_x, header.quatern_y, header.quatern_z],
        [-1.0, -2.0, 3.0]
    );
    assert_eq!(header.xyzt_units, 10, "seconds kept, millimetres written");
    // The move is 8.25 slices along k: no written slice is an acquired one.
    let kept = crate::NiftiAnnotations {
        slice_timing: crate::NiftiSliceTiming::default(),
        ..metadata.annotations
    };
    assert_eq!(header.annotations, kept);
    assert_eq!(header.extensions, metadata.extensions);
    let document = NiftiDocument::read(&output)?;
    assert_eq!(
        document.header().spatial_forms,
        SpatialFormRelation::CompatibleHandedness
    );
    Ok(())
}

#[test]
fn a_new_image_gets_an_itk_style_qform_beside_its_sform() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("new.nii");
    let direction = Direction::from_row_major([0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);
    let image = ritk_image::Image::from_flat_on(
        vec![0.0_f32; 24],
        [2, 3, 4],
        Point::new([11.5, -7.25, 3.0]),
        Spacing::new([0.8, 1.2, 2.5]),
        direction,
        &SequentialBackend,
    )?;
    write_nifti(&path, &image, &SequentialBackend)?;
    let mut header = NiftiHeader::parse(&fs::read(&path)?)?;
    assert_eq!((header.qform_code, header.sform_code), (1, 1));
    let sform = header.affine_precise()?;
    header.sform_code = 0;
    let qform = header.affine_precise()?;
    for (q, s) in qform.iter().flatten().zip(sform.iter().flatten()) {
        assert!((q - s).abs() < 1e-6, "qform {qform:?} != sform {sform:?}");
    }
    assert_eq!(header.annotations, NiftiMetadata::default().annotations);
    Ok(())
}

#[test]
fn ranks_one_and_two_read_as_volumes_and_keep_their_rank() -> Result<()> {
    let dir = tempdir()?;
    for (dim, shape) in [
        ([1, 5, 1, 1, 1, 1, 1, 1], [1, 1, 5]),
        ([2, 2, 3, 1, 1, 1, 1, 1], [1, 3, 2]),
    ] {
        let fixture = Fixture {
            dim,
            ..Fixture::new(1)
        };
        let source = float_document(&fixture, voxels(dim));
        let path = dir.path().join("low.nii");
        fs::write(&path, &source)?;
        assert_eq!(read_nifti(&path, &SequentialBackend)?.shape(), shape);
        assert_eq!(
            image_round_trip(dir.path(), &source)?,
            source,
            "rank {}",
            dim[0]
        );
    }
    Ok(())
}

#[test]
fn rank_five_with_components_is_a_typed_error_for_the_image_readers() -> Result<()> {
    let dir = tempdir()?;
    let dim = [5, 2, 3, 4, 1, 3, 1, 1];
    let fixture = Fixture {
        dim,
        ..Fixture::new(1)
    };
    let path = dir.path().join("vector.nii");
    fs::write(&path, float_document(&fixture, voxels(dim)))?;
    for error in [
        read_nifti(&path, &SequentialBackend)
            .map(drop)
            .expect_err("rank 5"),
        read_nifti_series(&path, &SequentialBackend)
            .map(drop)
            .expect_err("rank 5"),
    ] {
        let rank = error
            .downcast_ref::<NiftiRankError>()
            .unwrap_or_else(|| panic!("typed rank error: {error:#}"));
        assert_eq!((rank.rank, rank.extents), (5, [2, 3, 4, 1, 3, 1, 1]));
    }
    Ok(())
}

#[test]
fn rank_five_with_unit_extra_axes_reads_as_a_series_and_keeps_its_rank() -> Result<()> {
    let dir = tempdir()?;
    let dim = [5, 2, 3, 4, 2, 1, 1, 1];
    let fixture = Fixture {
        dim,
        ..Fixture::new(2)
    };
    let source = float_document(&fixture, voxels(dim));
    assert_eq!(image_round_trip(dir.path(), &source)?, source);
    Ok(())
}

#[test]
fn paired_files_carry_extensions_in_the_header_member() -> Result<()> {
    let dir = tempdir()?;
    let fixture = Fixture::new(1);
    let path = dir.path().join("in.nii");
    fs::write(&path, float_document(&fixture, voxels(fixture.dim)))?;
    let (image, mut metadata) = read_nifti_with_metadata(&path, &SequentialBackend)?;
    metadata.extensions.push(NiftiExtension::new(
        NiftiExtension::COMMENT,
        b"added".to_vec(),
    ));
    let pair = dir.path().join("pair.hdr");
    write_nifti_with_metadata(&pair, &image, &metadata, &SequentialBackend)?;
    let (_, read_back) = read_nifti_with_metadata(dir.path().join("pair.img"), &SequentialBackend)?;
    assert_eq!(read_back.annotations, metadata.annotations);
    assert_eq!(read_back.extensions.len(), 4);
    assert_eq!(&read_back.extensions[3].data()[..5], b"added");
    Ok(())
}
