use super::{
    lenient_qfac_from_pixdim, lenient_spatial_pixdim, HeaderDims, HeaderSpatial, NiftiDatatype,
    NiftiHeader,
};
use crate::{NiftiDocument, NiftiDocumentError, NiftiStoredReadError};
use coeus_core::SequentialBackend;
use std::fs;
use tempfile::tempdir;

fn qform_header(qform_code: i32, sform_code: i32, pixdim: [f64; 8]) -> NiftiHeader {
    let mut header = NiftiHeader::new_volume(
        HeaderDims {
            nx: 1,
            ny: 1,
            nz: 1,
        },
        NiftiDatatype::Float32,
        HeaderSpatial {
            pixdim,
            srow_x: [1.0, 0.0, 0.0, 0.0],
            srow_y: [0.0, 1.0, 0.0, 0.0],
            srow_z: [0.0, 0.0, 1.0, 0.0],
        },
    )
    .expect("valid header");
    header.qform_code = qform_code;
    header.sform_code = sform_code;
    header
}

fn nifti_bytes(header: &NiftiHeader) -> Vec<u8> {
    let mut bytes = header.encode();
    bytes.resize(header.vox_offset, 0);
    bytes.extend_from_slice(&1.0_f32.to_le_bytes());
    bytes
}

fn read_spacing(header: &NiftiHeader) -> [f64; 3] {
    let dir = tempdir().expect("temporary directory");
    let path = dir.path().join("qform.nii");
    fs::write(&path, nifti_bytes(header)).expect("fixture writes");
    crate::read_nifti(&path, &SequentialBackend)
        .expect("read_nifti accepts lenient qform/pixdim")
        .spacing()
        .to_array()
}

#[test]
fn lenient_validators_match_nifti1_io_and_reject_non_finite() {
    assert_eq!(lenient_qfac_from_pixdim(2.0).expect("2.0"), 1.0);
    assert_eq!(lenient_qfac_from_pixdim(-2.0).expect("-2.0"), -1.0);
    assert_eq!(lenient_qfac_from_pixdim(0.0).expect("0.0"), 1.0);
    assert_eq!(lenient_qfac_from_pixdim(-0.0).expect("-0.0"), 1.0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(lenient_qfac_from_pixdim(bad).is_err());
    }

    let pixdim = [1.0, 2.0, 0.0, -1.5, 1.0, 1.0, 1.0, 1.0];
    assert_eq!(
        lenient_spatial_pixdim(pixdim).expect("lenient"),
        [2.0, 1.0, 1.0]
    );
    for index in 1..=3 {
        let mut bad = [1.0; 8];
        bad[index] = f64::NAN;
        assert!(lenient_spatial_pixdim(bad).is_err());
        bad[index] = f64::INFINITY;
        assert!(lenient_spatial_pixdim(bad).is_err());
    }
}

#[test]
fn affine_precise_and_read_nifti_accept_lenient_qform_and_pixdim() {
    let cases = [
        (
            [2.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0],
            4.0,
            [4.0, 3.0, 2.0],
        ),
        (
            [-2.0, 2.0, 3.0, 4.0, 1.0, 1.0, 1.0, 1.0],
            -4.0,
            [4.0, 3.0, 2.0],
        ),
        (
            [1.0, 2.0, 0.0, 4.0, 1.0, 1.0, 1.0, 1.0],
            4.0,
            [4.0, 1.0, 2.0],
        ),
        (
            [1.0, 2.0, 3.0, -1.5, 1.0, 1.0, 1.0, 1.0],
            1.0,
            [1.0, 3.0, 2.0],
        ),
    ];

    for (pixdim, expected_z, expected_spacing) in cases {
        let hdr = qform_header(1, 0, pixdim);
        let affine = hdr.affine_precise().expect("lenient qform affine");
        assert_eq!(affine[2][2], expected_z);
        assert_eq!(read_spacing(&hdr), expected_spacing);
    }

    for (pixdim, expected_spacing) in [
        ([1.0, 2.0, 0.0, 4.0, 1.0, 1.0, 1.0, 1.0], [4.0, 1.0, 2.0]),
        ([1.0, 2.0, 3.0, -1.5, 1.0, 1.0, 1.0, 1.0], [1.0, 3.0, 2.0]),
    ] {
        let hdr = qform_header(0, 0, pixdim);
        let affine = hdr.affine_precise().expect("lenient fallback affine");
        assert_eq!([affine[2][2], affine[1][1], affine[0][0]], expected_spacing);
        assert_eq!(read_spacing(&hdr), expected_spacing);
    }
}

#[test]
fn document_and_stored_boundaries_stay_strict() {
    for pixdim in [
        [2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [-2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, -1.5, 1.0, 1.0, 1.0, 1.0],
    ] {
        let both = nifti_bytes(&qform_header(1, 1, pixdim));
        assert!(matches!(
            NiftiDocument::from_bytes(&both),
            Err(NiftiDocumentError::SpatialForms(_))
        ));

        let qform_only = nifti_bytes(&qform_header(1, 0, pixdim));
        let doc = NiftiDocument::from_bytes(&qform_only).expect("qform-only parses");
        assert!(matches!(
            doc.to_stored_series(),
            Err(NiftiStoredReadError::Spatial(_))
        ));
    }
}
