//! One geometry as NIfTI, as a header-only Analyze pair and as a pair with an
//! SPM `.mat`: every reading puts a voxel at the same LPS point (#1675).
//!
//! The geometry is a 3 × 4 × 5 grid with `pixdim = 2 3 4` and SPM
//! `originator = 3 2 4`. nibabel (`Spm99AnalyzeHeader.get_origin_affine`)
//! gives it the RAS affine with zooms `(-2, 3, 4)` and translation
//! `-(originator - 1) · zooms = -(2, 1, 3) · (-2, 3, 4) = (4, -3, -12)`:
//!
//! ```text
//! A = [[-2, 0, 0,   4],
//!      [ 0, 3, 0,  -3],
//!      [ 0, 0, 4, -12]]
//! ```
//!
//! which is what nibabel writes as the NIfTI sform of the same image. File
//! voxel `(i, j, k) = (1, 3, 4)` is RAS `(-2 + 4, 9 - 3, 16 - 12) = (2, 6, 4)`,
//! LPS `(-2, -6, 4)`; voxel 0 is RAS `(4, -3, -12)`, LPS `(-4, 3, -12)`.
//! nibabel's sidecar `mat = A · from_111` subtracts each row's step sum from
//! its translation: `(4 + 2, -3 - 3, -12 - 4) = (6, -6, -16)`.

use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_image::Image;
use ritk_spatial::Point;
use tempfile::tempdir;

use super::spm_mat::nibabel_mat;
use super::{analyze_header, write_analyze_fixture};
use crate::codec::write_le;
use crate::{analyze_direction, read_analyze, DT_FLOAT};

/// File extents `[nx, ny, nz]`.
const SHAPE: [i16; 3] = [3, 4, 5];
/// File voxel `(i, j, k)` as RITK's tensor index `[k, j, i]`.
const VOXEL: [f64; 3] = [4.0, 3.0, 1.0];
/// Its LPS point, derived by hand above.
const VOXEL_LPS: [f64; 3] = [-2.0, -6.0, 4.0];
/// Voxel 0's LPS point.
const ORIGIN_LPS: [f64; 3] = [-4.0, 3.0, -12.0];
/// nibabel's RAS affine `A`, rows without `[0, 0, 0, 1]`.
const RAS: [[f32; 4]; 3] = [
    [-2.0, 0.0, 0.0, 4.0],
    [0.0, 3.0, 0.0, -3.0],
    [0.0, 0.0, 4.0, -12.0],
];

fn voxel_count() -> usize {
    SHAPE.iter().map(|&extent| extent as usize).product()
}

/// A single-file NIfTI-1 stream with sform `A` (code 1) and no qform, as
/// nibabel saves the image.
fn nifti_bytes() -> Vec<u8> {
    let mut bytes = vec![0_u8; 352];
    write_le::<i32>(&mut bytes, 0, 348);
    for (index, value) in [3, SHAPE[0], SHAPE[1], SHAPE[2], 1, 1, 1, 1]
        .into_iter()
        .enumerate()
    {
        write_le::<i16>(&mut bytes, 40 + 2 * index, value);
    }
    write_le::<i16>(&mut bytes, 70, DT_FLOAT);
    write_le::<i16>(&mut bytes, 72, 32);
    for (index, value) in [1.0_f32, 2.0, 3.0, 4.0, 1.0].into_iter().enumerate() {
        write_le::<f32>(&mut bytes, 76 + 4 * index, value);
    }
    write_le::<f32>(&mut bytes, 108, 352.0);
    write_le::<f32>(&mut bytes, 112, 1.0);
    bytes[123] = 2; // xyzt_units: millimetres
    write_le::<i16>(&mut bytes, 254, 1); // sform_code: scanner
    for (row, values) in RAS.iter().enumerate() {
        for (col, &value) in values.iter().enumerate() {
            write_le::<f32>(&mut bytes, 280 + 16 * row + 4 * col, value);
        }
    }
    bytes[344..348].copy_from_slice(b"n+1\0");
    bytes.extend(std::iter::repeat_n(0_u8, 4 * voxel_count()));
    bytes
}

/// An Analyze header with `pixdim` and `originator` set.
fn analyze_pair_header(pixdim: [f32; 3], originator: [i16; 3]) -> [u8; 348] {
    let mut header = analyze_header(DT_FLOAT, 32, SHAPE);
    for (offset, value) in [80, 84, 88].into_iter().zip(pixdim) {
        write_le::<f32>(&mut header, offset, value);
    }
    for (offset, value) in [253, 255, 257].into_iter().zip(originator) {
        write_le::<i16>(&mut header, offset, value);
    }
    header
}

fn assert_frame(name: &str, image: &Image<f32, SequentialBackend, 3>) {
    assert_eq!(
        image.continuous_index_to_physical_point(&ritk_spatial::ContinuousIndex::new(VOXEL)),
        Point::new(VOXEL_LPS),
        "{name}: voxel (1, 3, 4)"
    );
    assert_eq!(image.origin().to_array(), ORIGIN_LPS, "{name}: voxel 0");
    assert_eq!(image.spacing().to_array(), [4.0, 3.0, 2.0], "{name}");
    assert_eq!(*image.direction(), analyze_direction(), "{name}");
}

#[test]
fn nifti_and_analyze_with_and_without_a_sidecar_agree() -> Result<()> {
    let nifti = ritk_nifti::read_nifti_from_bytes(&nifti_bytes(), &SequentialBackend)?;
    assert_frame("NIfTI", &nifti);

    let directory = tempdir()?;
    let path = directory.path().join("frame.hdr");
    let payload = vec![0_u8; 4 * voxel_count()];
    write_analyze_fixture(
        &path,
        &analyze_pair_header([2.0, 3.0, 4.0], [3, 2, 4]),
        &payload,
    )?;
    assert_frame(
        "header-only Analyze",
        &read_analyze(&path, &SequentialBackend)?,
    );

    // A header that disagrees, so only the sidecar can give the geometry.
    write_analyze_fixture(&path, &analyze_pair_header([1.0; 3], [0; 3]), &payload)?;
    let mat = [
        [-2.0, 0.0, 0.0, 6.0],
        [0.0, 3.0, 0.0, -6.0],
        [0.0, 0.0, 4.0, -16.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    std::fs::write(
        path.with_extension("mat"),
        nibabel_mat(&[("mat", mat)], false),
    )?;
    assert_frame(
        "Analyze with .mat",
        &read_analyze(&path, &SequentialBackend)?,
    );
    Ok(())
}
