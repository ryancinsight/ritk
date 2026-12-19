use super::*;
use crate::header::{HeaderDims, HeaderSpatial, NiftiDatatype};
use tempfile::tempdir;

fn document_bytes(sform_x: f64) -> Vec<u8> {
    let mut header = NiftiHeader::new_volume(
        HeaderDims {
            nx: 2,
            ny: 1,
            nz: 1,
        },
        NiftiDatatype::Float32,
        HeaderSpatial {
            pixdim: [1.0; 8],
            srow_x: [sform_x, 0.0, 0.0, 0.0],
            srow_y: [0.0, 1.0, 0.0, 0.0],
            srow_z: [0.0, 0.0, 1.0, 0.0],
        },
    )
    .expect("valid test header");
    header.qform_code = 1;
    header.sform_code = 2;
    header.vox_offset = 368;
    let mut bytes = header.encode();
    bytes.extend_from_slice(&[1, 0, 0, 0]);
    bytes.extend_from_slice(&16_i32.to_le_bytes());
    bytes.extend_from_slice(&6_i32.to_le_bytes());
    bytes.extend_from_slice(&[11, 22, 33, 44, 55, 66, 77, 88]);
    bytes.extend_from_slice(&0x8000_0000_u32.to_le_bytes());
    bytes.extend_from_slice(&0x7fc0_1234_u32.to_le_bytes());
    bytes
}

#[test]
fn document_round_trip_preserves_header_extension_and_sample_bits() {
    let bytes = document_bytes(1.0);
    let document = NiftiDocument::from_bytes(&bytes).expect("valid document");

    assert_eq!(document.sample_bytes(), &bytes[368..]);
    assert_eq!(document.header().qform_code, 1);
    assert_eq!(document.header().sform_code, 2);
    assert_eq!(document.header().bits_per_sample, 32);
    assert_eq!(
        document.header().spatial_forms,
        SpatialFormRelation::CompatibleHandedness
    );
    let directory = tempdir().expect("temporary directory is available");
    for name in ["roundtrip.nii", "roundtrip.nii.gz"] {
        let path = directory.path().join(name);
        document.write(&path).expect("document writes");
        let reread = NiftiDocument::read(path).expect("written document reads");
        assert_eq!(reread.uncompressed_bytes(), bytes);
    }
}

#[test]
fn gzip_member_boundaries_preserve_header_sample_and_trailing_bytes() {
    let mut bytes = document_bytes(1.0);
    let original_len = bytes.len();
    bytes.extend_from_slice(b"retained trailer");
    let directory = tempdir().expect("fixture directory");
    let path = directory.path().join("members.nii.gz");
    for split in [0, 17, 369, original_len, bytes.len()] {
        let mut stream = encode_gzip(&bytes[..split]).expect("first member");
        stream.extend(encode_gzip(&bytes[split..]).expect("second member"));
        fs::write(&path, &stream).expect("write gzip fixture");
        assert_eq!(
            NiftiDocument::from_bytes(&stream)
                .expect("document")
                .uncompressed_bytes(),
            bytes
        );
        assert_eq!(
            NiftiDocument::read(&path)
                .expect("file")
                .uncompressed_bytes(),
            bytes
        );
        let image = crate::read_nifti_from_bytes(&stream, &coeus_core::SequentialBackend)
            .expect("compute image reads samples across gzip members");
        let values = image.data_slice().expect("host pixels");
        assert_eq!(values[0].to_bits(), 0x8000_0000);
        assert!(values[1].is_nan());
    }
}

#[test]
fn invalid_second_gzip_member_preserves_existing_destination() {
    let bytes = document_bytes(1.0);
    let mut stream = encode_gzip(&bytes).expect("valid first member");
    let mut tail = encode_gzip(b"retained trailer").expect("second member");
    *tail.last_mut().expect("member size trailer") ^= 1;
    stream.extend(tail);
    let directory = tempdir().expect("fixture directory");
    let source = directory.path().join("broken.nii.gz");
    let output = directory.path().join("existing.nii");
    fs::write(&source, stream).expect("write source");
    fs::write(&output, &bytes).expect("existing output");
    assert!(matches!(
        transcode_nifti_document(source, &output),
        Err(NiftiDocumentError::Compression(_))
    ));
    assert_eq!(fs::read(output).expect("preserved output"), bytes);
}

#[test]
fn gzip_round_trip_drains_trailer_and_preserves_document() {
    let bytes = document_bytes(1.0);
    let encoded = encode_gzip(&bytes).expect("gzip encoding succeeds");

    let mut corrupt = encoded;
    let last = corrupt.last_mut().expect("gzip stream has a trailer");
    *last ^= 1;
    assert!(matches!(
        NiftiDocument::from_bytes(&corrupt),
        Err(NiftiDocumentError::Compression(_))
    ));
}

#[test]
fn opposite_qform_and_sform_handedness_is_explicit() {
    let document = NiftiDocument::from_bytes(&document_bytes(-1.0))
        .expect("both valid forms remain representable");
    assert_eq!(
        document.header().spatial_forms,
        SpatialFormRelation::HandednessConflict
    );
}

#[test]
fn singular_sform_only_document_is_rejected() {
    let mut bytes = document_bytes(1.0);
    let mut header = NiftiHeader::parse(&bytes).expect("initial document header parses");
    header.qform_code = 0;
    header.srow_y = header.srow_x;
    let encoded_header = header.encode();
    bytes[..encoded_header.len()].copy_from_slice(&encoded_header);

    assert!(matches!(
        NiftiDocument::from_bytes(&bytes),
        Err(NiftiDocumentError::DegenerateSform)
    ));
}

#[test]
fn invalid_source_does_not_change_existing_destination() {
    let directory = tempdir().expect("temporary directory is available");
    let source = directory.path().join("invalid.nii.gz");
    let destination = directory.path().join("existing.nii");
    fs::write(&source, [0x1f, 0x8b, 0, 0]).expect("invalid source fixture writes");
    fs::write(&destination, b"keep me").expect("destination fixture writes");

    assert!(transcode_nifti_document(&source, &destination).is_err());
    assert_eq!(
        fs::read(destination).expect("destination remains readable"),
        b"keep me"
    );
}
