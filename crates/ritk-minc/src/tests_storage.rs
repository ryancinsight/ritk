//! MINC2 image storage layouts beyond contiguous (#1477).
//!
//! libminc stores an image chunked, with the HDF5 deflate filter, whenever
//! compression or chunking is requested (`micreate_volume_image` in
//! <https://github.com/BIC-MNI/libminc/blob/master/libsrc2/volume.c>). The
//! fixtures in `tests/fixtures/chunked` were written by libhdf5 1.10 through
//! those same calls (see `generate.py` there); consus-hdf5's writer cannot
//! yet place a chunked dataset inside a sub-group. Each test reads one and
//! requires the voxels and geometry of the same volume written contiguous.

use super::scaled_fixture::{write_scaled_integer_fixture, ImageRangeFixture};
use super::B;
use consus_hdf5::dataset::StorageLayout;
use consus_hdf5::file::Hdf5File;
use ritk_image::Image;
use std::path::{Path, PathBuf};

/// The fixtures' volumes, as `generate.py` writes them. Chunks are
/// `ceil(extent / 2)` per axis: the even shape tiles exactly, the odd shape
/// has a partial edge chunk on every axis.
const ALIGNED: [usize; 3] = [4, 6, 40];
const EDGE: [usize; 3] = [3, 9, 41];
const VALID_RANGE: [i16; 2] = [0, 100];
const MINIMA: [f64; 4] = [-1_000.0, 0.0, 10.0, -5.0];
const MAXIMA: [f64; 4] = [1_000.0, 200.0, 20.0, 5.0];
/// HDF5 filter identifier of deflate (HDF5 File Format Specification,
/// "Filter Pipeline Message", filter 1).
const DEFLATE_FILTER: u16 = 1;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/chunked")
        .join(name)
}

fn stored_voxels(shape: [usize; 3]) -> Vec<i16> {
    (0..shape.iter().product::<usize>())
        .map(|index| i16::try_from(index * 7 % 101).expect("invariant: value below 101"))
        .collect()
}

/// The same volume written contiguous by consus-hdf5, read back.
fn contiguous_twin(shape: [usize; 3]) -> Image<f32, B, 3> {
    let directory = tempfile::tempdir().expect("create temporary directory");
    let path = directory.path().join("contiguous.mnc");
    write_scaled_integer_fixture(
        &path,
        &stored_voxels(shape),
        shape,
        VALID_RANGE,
        ImageRangeFixture::Complete {
            minima: &MINIMA[..shape[0]],
            maxima: &MAXIMA[..shape[0]],
        },
    )
    .expect("write contiguous MINC2 twin");
    crate::read_minc(&path, &B::default()).expect("read contiguous MINC2 twin")
}

/// The fixture must really use the layout under test, or the comparison
/// would pass trivially through the contiguous path.
fn assert_chunked(path: &Path, filters: &[u16]) {
    let file = Hdf5File::open(std::fs::File::open(path).expect("open fixture"))
        .expect("parse fixture HDF5");
    for dataset_path in [crate::IMAGE_PATH, "minc-2.0/image/0/image-min"] {
        let address = file.open_path(dataset_path).expect("locate dataset");
        let dataset = file.dataset_at(address).expect("dataset metadata");
        assert_eq!(dataset.layout, StorageLayout::Chunked, "{dataset_path}");
        assert_eq!(dataset.filters, filters, "{dataset_path}");
    }
}

/// MINC real value `min + (stored − vmin) · (max − min) / (vmax − vmin)` per
/// slice (MINC pixel-conversion contract,
/// <https://www.bic.mni.mcgill.ca/software/minc/prog_guide/node19.html>).
fn expected_real_values(shape: [usize; 3]) -> Vec<f32> {
    let slice_length = shape[1] * shape[2];
    stored_voxels(shape)
        .iter()
        .enumerate()
        .map(|(index, &stored)| {
            let slice = index / slice_length;
            let fraction =
                f64::from(stored - VALID_RANGE[0]) / f64::from(VALID_RANGE[1] - VALID_RANGE[0]);
            (MINIMA[slice] + fraction * (MAXIMA[slice] - MINIMA[slice])) as f32
        })
        .collect()
}

fn assert_matches_contiguous_twin(name: &str, shape: [usize; 3], filters: &[u16]) {
    let path = fixture(name);
    assert_chunked(&path, filters);
    let stored = crate::read_minc(&path, &B::default()).expect("read chunked MINC2 fixture");
    let contiguous = contiguous_twin(shape);

    assert_eq!(stored.shape(), shape);
    let voxels = stored.data_slice().expect("host data");
    assert_eq!(voxels, contiguous.data_slice().expect("host data"));
    for (index, (&got, &want)) in voxels.iter().zip(&expected_real_values(shape)).enumerate() {
        assert!(
            (got - want).abs() <= 1e-3,
            "voxel {index}: {got} versus {want}"
        );
    }
    assert_eq!(stored.origin(), contiguous.origin());
    assert_eq!(stored.spacing(), contiguous.spacing());
    assert_eq!(stored.direction(), contiguous.direction());
}

#[test]
fn read_minc_decodes_chunked_image_like_contiguous_twin() {
    assert_matches_contiguous_twin("chunked.mnc", ALIGNED, &[]);
}

#[test]
fn read_minc_decodes_chunked_deflate_image_like_contiguous_twin() {
    assert_matches_contiguous_twin("chunked-deflate.mnc", ALIGNED, &[DEFLATE_FILTER]);
}

/// libhdf5 stores every chunk at the full chunk size, edge chunks included
/// (HDF5 User's Guide, "Chunking in HDF5": a partial edge chunk is still
/// allocated and written whole). consus-hdf5 0.5.0 expects a v1 B-tree edge
/// chunk to decode to the trimmed extent and rejects the file with "decoded
/// chunk byte length does not match edge chunk shape". Most libminc volumes
/// have extents that are not multiples of the chunk size, so this stays the
/// acceptance test for the consus fix.
#[test]
#[ignore = "consus-hdf5 0.5.0 rejects full-size HDF5 edge chunks; needs a consus fix"]
fn read_minc_decodes_libhdf5_edge_chunks_like_contiguous_twin() {
    assert_matches_contiguous_twin("chunked-deflate-edge.mnc", EDGE, &[DEFLATE_FILTER]);
}
