//! Cross-encoder comparison using MR_small Part 10 files bundled by pydicom.

use super::super::{load_volume_from_bytes, load_volume_from_path};
use crate::presentation::PresentationFrame;
use crate::render::{NamedColorMap, WindowLevel};
use std::path::PathBuf;

#[test]
#[ignore = "requires RITK_PYDICOM_TEST_FILES pointing to pydicom/data/test_files"]
fn independent_lossless_mr_encodings_preserve_every_voxel_and_displayed_sample() {
    let fixtures =
        PathBuf::from(std::env::var_os("RITK_PYDICOM_TEST_FILES").expect("pydicom fixtures"));
    // These are alternative encodings of one acquisition. The file loader
    // discovers sibling instances, so give each encoding its own series folder.
    let load_file = |filename: &str, bytes: &[u8]| {
        let series = tempfile::tempdir().expect("isolated series folder");
        let instance = series.path().join(filename);
        std::fs::write(&instance, bytes).expect("stage the packaged instance");
        load_volume_from_path(&instance).expect("load isolated series")
    };
    let raw = load_file(
        "MR_small.dcm",
        &std::fs::read(fixtures.join("MR_small.dcm")).expect("uncompressed reference"),
    );
    assert_eq!(raw.shape, [1, 64, 64]);
    assert_eq!(raw.data[..4], [905., 1019., 1227., 1259.]);
    let render = |volume: &crate::LoadedVolume| {
        PresentationFrame::from_slice(
            volume,
            0,
            0,
            WindowLevel::new(600., 1200.),
            NamedColorMap::Grayscale,
        )
        .expect("render MR frame")
    };
    let reference = render(&raw);
    for filename in [
        "MR_small_implicit.dcm",
        "MR_small_bigendian.dcm",
        "MR_small_expb.dcm",
        "MR_small_RLE.dcm",
        "MR_small_jpeg_ls_lossless.dcm",
        "MR_small_jp2klossless.dcm",
    ] {
        let path = fixtures.join(filename);
        let bytes = std::fs::read(&path).expect("packaged compressed fixture");
        let from_file = load_file(filename, &bytes);
        let from_bytes = load_volume_from_bytes(filename, &bytes).expect("read compressed bytes");
        for volume in [from_file, from_bytes] {
            assert_eq!(volume.shape, raw.shape, "{filename}");
            assert_eq!(volume.spacing, raw.spacing, "{filename}");
            assert_eq!(volume.direction, raw.direction, "{filename}");
            assert_eq!(volume.origin, raw.origin, "{filename}");
            assert_eq!(volume.data.as_slice(), raw.data.as_slice(), "{filename}");
            assert_eq!(render(&volume), reference, "{filename}");
        }
    }
}

// FNV-1a over little-endian f32 samples from pydicom 3.0.2, ordered by
// dot(IPP, cross(IOP[0..3], IOP[3..6])). Use the middle plane on each axis
// to catch flipped or transposed reformats independently of the input codec.
fn check_mr_planes(volume: &crate::LoadedVolume, expected: [u64; 3]) {
    for (axis, hash) in expected.into_iter().enumerate() {
        let (pixels, width, height) = volume.extract_slice(axis, volume.shape[axis] / 2);
        let mut dimensions = volume.shape.to_vec();
        dimensions.remove(axis);
        assert_eq!([height, width], dimensions.as_slice());
        let actual = pixels
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .fold(0xcbf29ce484222325u64, |h, byte| {
                (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(actual, hash, "MRI reformat axis {axis}");
    }
}

#[test]
#[ignore = "requires the repository's 94-slice head MRI fixture"]
fn mr_t2_reformats_follow_patient_geometry() -> anyhow::Result<()> {
    let folder =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../test_data/2_head_mri_t2/DICOM");
    let volume = load_volume_from_path(folder)?;
    assert_eq!(volume.shape, [94, 512, 512]);
    assert_eq!(volume.spacing, [2.5, 0.5, 0.5]);
    check_mr_planes(
        &volume,
        [0x3376e26607b0b50d, 0x8ce14f969c464fbf, 0xbe76b670138a692f],
    );
    Ok(())
}

#[test]
#[ignore = "requires DCM_QA_FRAG pointing to neurolabusc/dcm_qa_frag 8054340"]
fn mr_fragmented_jpeg_and_jpeg2000_reformats() -> anyhow::Result<()> {
    let root = PathBuf::from(std::env::var("DCM_QA_FRAG")?).join("In");
    // Distinct acquisitions with the same spatial grid, each with its own reference.
    for (series, expected) in [
        (
            "5001_anat-T1w_acq-tfl",
            [0x05da4e7f4b21bc66, 0x8a69aa3b52c19574, 0xccdcf45e1999f63f],
        ),
        (
            "6001_anat-T1w_acq-tfl",
            [0x12091463cc3ab6b0, 0x2e7184323c20e168, 0x7971ca5583f8d548],
        ),
    ] {
        let volume = load_volume_from_path(root.join(series))?;
        assert_eq!(volume.shape, [96, 128, 128]);
        assert_eq!(volume.spacing, [2.; 3]);
        check_mr_planes(&volume, expected);
    }
    Ok(())
}
