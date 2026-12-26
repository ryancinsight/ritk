//! Header fields, extensions and every rank through `NiftiDocument` and the
//! stored-series conversion, plus repository files written by other tools.

use crate::test_fixture::{header_bytes, Fixture};
use crate::{read_nifti, NiftiDocument, NiftiExtension};
use coeus_core::SequentialBackend;
use flate2::read::MultiGzDecoder;
use ritk_image_io::SeriesAxis;
use std::io::Read;
use std::path::{Path, PathBuf};

/// An int16 document scaled by `2x - 1`, its samples `0, 1, 2, ...`.
fn int16_document(fixture: &Fixture) -> Vec<u8> {
    let mut bytes = header_bytes(fixture);
    let rank = fixture.dim[0] as usize;
    let count = fixture.dim[1..=rank].iter().product::<i64>();
    for value in 0..count {
        bytes.extend_from_slice(&(value as i16).to_le_bytes());
    }
    bytes
}

fn scaled(version: u8, dim: [i64; 8]) -> Fixture {
    Fixture {
        dim,
        datatype: (4, 16),
        scl: (2.0, -1.0),
        ..Fixture::new(version)
    }
}

fn stored_round_trip(source: &[u8]) -> Vec<u8> {
    let document = NiftiDocument::from_bytes(source).expect("fixture document");
    let series = document.to_stored_series().expect("stored read");
    NiftiDocument::from_stored_series_with_metadata("nifti", &series, document.metadata(), [])
        .expect("stored write")
        .uncompressed_bytes()
        .to_vec()
}

#[test]
fn stored_round_trip_keeps_every_header_field_bit_exact() {
    for version in [1, 2] {
        let source = int16_document(&scaled(version, [3, 2, 3, 4, 1, 1, 1, 1]));
        assert_eq!(stored_round_trip(&source), source, "NIfTI-{version}");
    }
}

#[test]
fn every_rank_opens_as_a_document_and_round_trips_through_stored_series() {
    let cases: [([i64; 8], usize, SeriesAxis); 7] = [
        ([1, 6, 1, 1, 1, 1, 1, 1], 1, SeriesAxis::SingleVolume),
        ([2, 3, 2, 1, 1, 1, 1, 1], 1, SeriesAxis::SingleVolume),
        ([3, 2, 3, 2, 1, 1, 1, 1], 1, SeriesAxis::SingleVolume),
        ([4, 2, 3, 2, 3, 1, 1, 1], 3, SeriesAxis::List),
        ([5, 2, 1, 2, 1, 3, 1, 1], 3, SeriesAxis::Unspecified),
        ([6, 2, 1, 2, 2, 1, 3, 1], 6, SeriesAxis::Unspecified),
        ([7, 2, 1, 1, 2, 1, 2, 2], 8, SeriesAxis::Unspecified),
    ];
    for version in [1, 2] {
        for (dim, volumes, axis) in &cases {
            let source = int16_document(&scaled(version, *dim));
            let document = NiftiDocument::from_bytes(&source).expect("every rank opens");
            let rank = dim[0] as usize;
            assert_eq!(document.header().rank(), rank);
            let extents = document.header().extents();
            assert_eq!(extents[rank..], vec![1; 7 - rank][..], "unit past the rank");
            let series = document.to_stored_series().expect("every rank reads");
            assert_eq!(series.volumes().len(), *volumes, "rank {rank}");
            assert_eq!(series.axis(), axis, "rank {rank}");
            // File order: dim[1] fastest, so volume v holds samples v*n.. .
            let per_volume = dim[1..=3.min(rank)].iter().product::<i64>() as usize;
            let last = series.volumes().last().expect("nonempty");
            assert_eq!(
                last.samples().integer_at(0),
                Some(((volumes - 1) * per_volume) as i128)
            );
            assert_eq!(
                stored_round_trip(&source),
                source,
                "NIfTI-{version} rank {rank}"
            );
        }
    }
}

#[test]
fn without_metadata_a_rank_seven_series_is_written_as_rank_four() {
    let source = int16_document(&scaled(1, [7, 2, 1, 1, 2, 1, 2, 2]));
    let series = NiftiDocument::from_bytes(&source)
        .expect("opens")
        .to_stored_series()
        .expect("reads");
    let written = NiftiDocument::from_stored_series("nifti", &series, crate::NiftiVersion::One, [])
        .expect("writes");
    assert_eq!(written.header().rank(), 4);
    assert_eq!(written.header().extents()[3], 8);
    assert_eq!(written.sample_bytes(), &source[source.len() - 32..]);
}

fn repository(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test_data")
        .join(path)
}

/// dcm2niix-era OpenNeuro T1w with an AFNI extension (ecode 4, esize 2144)
/// before `vox_offset` 2496.
#[test]
fn a_repository_afni_extension_is_parsed_and_re_encoded_bit_exact() {
    let file = std::fs::File::open(repository("openneuro/sub-01_T1w.nii.gz")).expect("fixture");
    let mut prefix = Vec::new();
    MultiGzDecoder::new(file)
        .take(2496)
        .read_to_end(&mut prefix)
        .expect("gzip prefix");
    let header = crate::header::NiftiHeader::parse(&prefix).expect("header with extension");
    assert_eq!(header.vox_offset, 2496);
    assert_eq!(header.extensions.len(), 1);
    assert_eq!(header.extensions[0].code, NiftiExtension::AFNI);
    assert_eq!(header.extensions[0].data().len(), 2144 - 8);
    assert!(header.extensions[0].data().starts_with(b"<?xml"));
    assert_eq!(header.encode_prefix().expect("re-encodes"), prefix);
}

fn nifti_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("test_data directory") {
        let path = entry.expect("directory entry").path();
        let name = path.to_string_lossy();
        if path.is_dir() {
            nifti_files(&path, files);
        } else if name.ends_with(".nii") || name.ends_with(".nii.gz") {
            files.push(path);
        }
    }
}

/// Every repository NIfTI file the crate reads re-encodes byte for byte
/// through `NiftiDocument::metadata`, `to_stored_series` and
/// `from_stored_series_with_metadata`: header, reserved bytes, extensions,
/// `scl_slope = 0` (dcm2niix's unscaled OpenNeuro T1w) and samples.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "phase diagnostics retained by nextest on a fixture deadline failure"
)]
fn every_repository_file_round_trips_byte_identical_through_stored_series() {
    use std::time::Instant;

    let mut files = Vec::new();
    nifti_files(&repository(""), &mut files);
    files.sort();
    let mut unsupported = Vec::new();
    let mut round_tripped = 0;
    for path in &files {
        let name = path.strip_prefix(repository("")).expect("under test_data");
        eprintln!("NIFTI_FIXTURE {} read start", name.display());
        let start = Instant::now();
        let Ok(document) = NiftiDocument::read(path) else {
            eprintln!(
                "NIFTI_FIXTURE {} unsupported read_ms={}",
                name.display(),
                start.elapsed().as_millis()
            );
            unsupported.push(name.to_path_buf());
            continue;
        };
        let read_elapsed = start.elapsed();
        eprintln!(
            "NIFTI_FIXTURE {} stored read start bytes={} read_ms={}",
            name.display(),
            document.uncompressed_bytes().len(),
            read_elapsed.as_millis()
        );
        let start = Instant::now();
        let series = document.to_stored_series().expect("stored read");
        let stored_elapsed = start.elapsed();
        eprintln!(
            "NIFTI_FIXTURE {} stored write start stored_ms={}",
            name.display(),
            stored_elapsed.as_millis()
        );
        let start = Instant::now();
        let written = NiftiDocument::from_stored_series_with_metadata(
            "nifti",
            &series,
            document.metadata(),
            [],
        )
        .expect("stored write");
        let write_elapsed = start.elapsed();
        eprintln!(
            "NIFTI_FIXTURE {} compare start write_ms={}",
            name.display(),
            write_elapsed.as_millis()
        );
        let start = Instant::now();
        assert!(
            written.uncompressed_bytes() == document.uncompressed_bytes(),
            "{} differs after a stored round trip",
            name.display()
        );
        eprintln!(
            "NIFTI_FIXTURE {} compare_ms={}",
            name.display(),
            start.elapsed().as_millis()
        );
        round_tripped += 1;
    }
    // RGB24 (datatype 128) is not a scalar sample type.
    assert_eq!(
        unsupported,
        [PathBuf::from("ants_example").join("visiblehuman.nii.gz")]
    );
    assert_eq!(round_tripped, 15);
}

/// ANTs atlas slice written as a rank-2 NIfTI-1 file (dim = 2, 256, 256).
#[test]
fn a_repository_rank_two_file_reads_as_a_single_slice_volume() {
    let image = read_nifti(
        repository("registration/brain_mni/ants_r27.nii.gz"),
        &SequentialBackend,
    )
    .expect("rank-2 file reads");
    assert_eq!(image.shape(), [1, 256, 256]);
    let document = NiftiDocument::read(repository("registration/brain_mni/ants_r27.nii.gz"))
        .expect("rank-2 document");
    assert_eq!(document.header().rank(), 2);
    assert_eq!(
        document.metadata().source_dimensions().map(|dim| dim[0]),
        Some(2)
    );
}
