#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
use super::*;
use crate::format::dicom::rle_fixture::build_rle_fragment_from_planes;
use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::FileMetaBuilder;
use ritk_dicom::dataset::{DataElement, PixelFragments, PrimitiveValue, SmallVec, VR};

fn write_multiframe(
    path: &Path,
    samples_per_pixel: u16,
    photometric: &str,
    planar_configuration: Option<u16>,
    samples: Vec<u8>,
) {
    write_multiframe_with_dims(
        path,
        samples_per_pixel,
        photometric,
        planar_configuration,
        1,
        2,
        samples,
    );
}

#[allow(clippy::too_many_arguments, reason = "ratchet RITK-LINT-1")]
fn write_multiframe_with_dims(
    path: &Path,
    samples_per_pixel: u16,
    photometric: &str,
    planar_configuration: Option<u16>,
    rows: u16,
    cols: u16,
    samples: Vec<u8>,
) {
    let mut obj = multiframe_dataset(
        samples_per_pixel,
        photometric,
        planar_configuration,
        [rows, cols],
    );
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        PrimitiveValue::from(samples),
    ));
    write_multiframe_object(obj, path, "1.2.840.10008.1.2.1");
}

/// A two-frame 8-bit multi-frame object without Pixel Data or file meta.
pub(super) fn multiframe_dataset(
    samples_per_pixel: u16,
    photometric: &str,
    planar_configuration: Option<u16>,
    [rows, cols]: [u16; 2],
) -> Dataset {
    let mut obj = Dataset::new();
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0016),
        VR::UI,
        PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.7.4"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from("2.25.4101"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0060),
        VR::CS,
        PrimitiveValue::from("OT"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0008),
        VR::IS,
        PrimitiveValue::from("2"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0002),
        VR::US,
        PrimitiveValue::from(samples_per_pixel),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0004),
        VR::CS,
        PrimitiveValue::from(photometric),
    ));
    if let Some(planar_configuration) = planar_configuration {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, 0x0006),
            VR::US,
            PrimitiveValue::from(planar_configuration),
        ));
    }
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        PrimitiveValue::from(rows),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        PrimitiveValue::from(cols),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0030),
        VR::DS,
        PrimitiveValue::from("0.5\\0.25"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0018, 0x0050),
        VR::DS,
        PrimitiveValue::from("2.0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0032),
        VR::DS,
        PrimitiveValue::from("1\\2\\3"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0037),
        VR::DS,
        PrimitiveValue::from("1\\0\\0\\0\\1\\0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0100),
        VR::US,
        PrimitiveValue::from(8_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0101),
        VR::US,
        PrimitiveValue::from(8_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0102),
        VR::US,
        PrimitiveValue::from(7_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0103),
        VR::US,
        PrimitiveValue::from(0_u16),
    ));
    obj
}

pub(super) fn write_multiframe_object(obj: Dataset, path: &Path, transfer_syntax: &str) {
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.7.4")
            .media_storage_sop_instance_uid("2.25.4101")
            .transfer_syntax(transfer_syntax),
    )
    .expect("file meta")
    .write_to_file(path)
    .expect("write RGB multiframe");
}

#[test]
fn read_dicom_color_multiframe_preserves_interleaved_rgb_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("rgb_mf.dcm");
    let expected = vec![
        255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 255.0,
    ];
    write_multiframe(
        &path,
        3,
        "RGB",
        Some(0),
        expected.iter().map(|v| *v as u8).collect(),
    );

    let volume = load_atlas_color_multiframe(&path).expect("load RGB MF");

    assert_eq!(volume.shape(), [2, 1, 2, 3]);
    let origin = volume.origin();
    assert_eq!([origin[0], origin[1], origin[2]], [1.0, 2.0, 3.0]);
    assert_eq!(
        [
            volume.spacing()[0],
            volume.spacing()[1],
            volume.spacing()[2]
        ],
        [2.0, 0.5, 0.25]
    );
    let samples = volume.data_slice().expect("contiguous native data");
    assert_eq!(samples, expected.as_slice());
}

#[test]
fn read_dicom_color_multiframe_bytes_preserve_interleaved_rgb_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("rgb_mf_bytes.dcm");
    let expected = vec![
        255.0, 0.0, 0.0, 0.0, 255.0, 0.0, 0.0, 0.0, 255.0, 255.0, 255.0, 255.0,
    ];
    write_multiframe(
        &path,
        3,
        "RGB",
        Some(0),
        expected.iter().map(|v| *v as u8).collect(),
    );
    let bytes = std::fs::read(&path).expect("read RGB multiframe bytes");

    let volume = load_color_multiframe_flat_from_bytes("rgb_mf_bytes.dcm", &bytes)
        .expect("load RGB multiframe bytes");
    assert_eq!(volume.shape, [2, 1, 2, 3]);
    assert_eq!(volume.data, expected);
    assert_eq!(volume.origin, Point::new([1.0, 2.0, 3.0]));
    assert_eq!(volume.spacing, Spacing::new([2.0, 0.5, 0.25]));
}

#[test]
fn read_dicom_color_multiframe_rejects_scalar_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("scalar_mf.dcm");
    write_multiframe(&path, 1, "MONOCHROME2", None, vec![1, 2, 3, 4]);
    let err = load_atlas_color_multiframe(&path).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("SamplesPerPixel=1"),
        "expected scalar rejection, got {msg}"
    );
}

/// Interleaved 8-bit RGB for two 2x3 frames: sample `c` of pixel `p` in
/// frame `f` is `100f + 10p + c + 1`.
fn two_frame_rgb() -> Vec<u8> {
    (0..12_u8)
        .flat_map(|p| (1..=3).map(move |c| 100 * (p / 6) + 10 * (p % 6) + c))
        .collect()
}

/// The R, G and B planes of one interleaved frame.
fn frame_planes(frame: &[u8]) -> [Vec<u8>; 3] {
    [0, 1, 2].map(|c| frame.iter().skip(c).step_by(3).copied().collect())
}

fn load_flat(path: &Path) -> ColorMultiFrameVolume {
    load_color_multiframe_flat(path).unwrap_or_else(|error| panic!("{path:?}: {error:#}"))
}

/// #1310: a native color-by-plane object (each frame R plane, G plane,
/// B plane) loads to exactly the samples of its interleaved encoding.
#[test]
fn read_dicom_color_multiframe_interleaves_native_color_by_plane() {
    let dir = tempfile::tempdir().expect("tempdir");
    let samples = two_frame_rgb();
    let by_plane: Vec<u8> = samples
        .chunks_exact(18)
        .flat_map(|frame| frame_planes(frame).concat())
        .collect();
    let interleaved_path = dir.path().join("interleaved.dcm");
    let planar_path = dir.path().join("planar.dcm");
    write_multiframe_with_dims(&interleaved_path, 3, "RGB", Some(0), 2, 3, samples.clone());
    write_multiframe_with_dims(&planar_path, 3, "RGB", Some(1), 2, 3, by_plane);

    let interleaved = load_flat(&interleaved_path);
    let planar = load_flat(&planar_path);
    let expected: Vec<f32> = samples.iter().copied().map(f32::from).collect();
    assert_eq!(interleaved.shape, [2, 2, 3, 3]);
    assert_eq!(planar.shape, interleaved.shape);
    assert_eq!(interleaved.data, expected);
    assert_eq!(planar.data, interleaved.data);
}

/// #1310: RLE Lossless decodes its R, G, B segments to interleaved samples,
/// so PlanarConfiguration 1 and 0 over the same payload load identically.
#[test]
fn read_dicom_color_multiframe_rle_ignores_planar_configuration() {
    let dir = tempfile::tempdir().expect("tempdir");
    let samples = two_frame_rgb();
    let expected: Vec<f32> = samples.iter().copied().map(f32::from).collect();
    let fragments: Vec<Vec<u8>> = samples
        .chunks_exact(18)
        .map(|frame| {
            let [red, green, blue] = frame_planes(frame);
            build_rle_fragment_from_planes(&[&red, &green, &blue], 3)
        })
        .collect();
    for planar in [1, 0] {
        let path = dir.path().join(format!("rle_planar_{planar}.dcm"));
        let mut obj = multiframe_dataset(3, "RGB", Some(planar), [2, 3]);
        let fragments: SmallVec<[Vec<u8>; 2]> = SmallVec::from_vec(fragments.clone());
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OB,
            PixelFragments::from_fragments(fragments),
        ));
        write_multiframe_object(obj, &path, "1.2.840.10008.1.2.5");
        let volume = load_flat(&path);
        assert_eq!(volume.shape, [2, 2, 3, 3], "PlanarConfiguration={planar}");
        assert_eq!(volume.data, expected, "PlanarConfiguration={planar}");
    }
}

/// PlanarConfiguration enumerates 0 and 1 only.
#[test]
fn read_dicom_color_multiframe_rejects_planar_configuration_two() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("planar_two_mf.dcm");
    write_multiframe(&path, 3, "RGB", Some(2), vec![0; 12]);
    let err = load_atlas_color_multiframe(&path).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("must be 0 (interleaved) or 1 (color-by-plane); declares 2"),
        "expected PlanarConfiguration rejection, got {msg}"
    );
}

#[test]
fn read_dicom_color_multiframe_rejects_hostile_dimensions_without_oom() {
    // Rows=60000, Columns=60000, NumberOfFrames=2 declares 60000 * 60000 * 3
    // RGB samples over 2 frames -- 86,400,000,000 bytes as `f32` -- while the
    // PixelData element supplies 12. The property is that this is refused
    // without an OOM, and the refusal now comes from the workspace budget,
    // which reads the declared dimensions and so rejects before any frame is
    // decoded or any buffer grown. That is strictly earlier than the
    // per-frame "out of range" this previously asserted, and the declared
    // byte count in the message is what proves the guard did its arithmetic
    // on the header rather than on anything allocated.
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("hostile_mf.dcm");
    write_multiframe_with_dims(&path, 3, "RGB", Some(0), 60000, 60000, vec![0u8; 12]);
    let err = load_atlas_color_multiframe(&path)
        .expect_err("hostile multiframe dimensions must error, not OOM");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("exceeds budget") && msg.contains("86400000000"),
        "expected the declared-size workspace budget rejection, got: {msg}"
    );
}
