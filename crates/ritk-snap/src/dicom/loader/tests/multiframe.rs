//! Multi-frame organization, channels, and its refusals.

use super::super::*;
use tempfile::tempdir;

use super::fixtures;
use crate::presentation::PresentationFrame;
use crate::render::{NamedColorMap, WindowLevel};

fn assert_slice_pixels(
    volume: &crate::LoadedVolume,
    axis: usize,
    index: usize,
    window: WindowLevel,
    colormap: NamedColorMap,
    expected: &[[u8; 4]],
) {
    let frame = PresentationFrame::from_slice(volume, axis, index, window, colormap)
        .expect("render DICOM fixture");
    assert_eq!(
        frame.rgba(),
        expected.as_flattened(),
        "axis {axis}, slice {index}"
    );
}

/// A multi-frame object must reach the RITK multi-frame reader as one spatial
/// volume. The ordinary series path requests frame zero and would therefore
/// lose the second frame; these assertions make that regression observable in
/// both filesystem and dropped-byte workflows.
#[test]
fn dicom_multiframe_file_and_bytes_preserve_all_frames_and_geometry() {
    let dir = tempdir().expect("create multiframe fixture directory");
    let (filename, bytes) =
        fixtures::write_multiframe(dir.path(), fixtures::MULTIFRAME_SHAPE[0], None)
            .expect("write multiframe fixture");
    let path = dir.path().join(&filename);
    let from_file = load_dicom_volume(&path).expect("load multiframe file");
    let from_bytes = load_volume_from_bytes(&filename, &bytes).expect("load multiframe bytes");
    let expected = [-8.0_f32, -6.0, -4.0, -2.0, 12.0, 14.0, 16.0, 18.0];

    for volume in [&from_file, &from_bytes] {
        assert_eq!(volume.data.as_slice(), expected);
        assert_eq!(volume.shape, fixtures::MULTIFRAME_SHAPE);
        assert_eq!(volume.channels, 1);
        assert_eq!(volume.spacing, [2.0, 1.5, 0.5]);
        assert_eq!(volume.origin, [10.0, 20.0, 30.0]);
        assert_eq!(
            volume.direction,
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
        );
        assert_eq!(volume.pixel_at(0, 0, 0), -8.0);
        assert_eq!(volume.pixel_at(1, 0, 0), 12.0);
        assert_eq!(
            volume
                .metadata
                .as_ref()
                .expect("multiframe metadata retained")
                .dimensions,
            fixtures::MULTIFRAME_SHAPE
        );
    }
    assert_eq!(from_file.source.as_deref(), Some(path.as_path()));
    assert_eq!(from_bytes.source, None);
}

/// The rendered axial frame must contain the second frame's values as well as
/// the decoded data, proving the viewer-facing image path is connected to the
/// multiframe reader rather than only a metadata probe.
#[test]
fn dicom_multiframe_render_uses_each_frame() {
    let dir = tempdir().expect("create multiframe render directory");
    let (filename, bytes) =
        fixtures::write_multiframe(dir.path(), 2, None).expect("write multiframe render fixture");
    let volume = load_volume_from_bytes(&filename, &bytes).expect("load multiframe render input");
    let window = WindowLevel::new(5.0, 26.0);

    for (index, values) in [[0, 20, 41, 61], [204, 224, 245, 255]]
        .into_iter()
        .enumerate()
    {
        let expected = values.map(|v| [v, v, v, 255]);
        assert_slice_pixels(
            &volume,
            0,
            index,
            window,
            NamedColorMap::Grayscale,
            &expected,
        );
    }
}

/// The real RITK RGB multi-frame decoder and both viewer-facing ingress paths
/// preserve every color channel through all three orthogonal slice views.
#[test]
fn dicom_color_multiframe_preserves_channels_and_display() {
    let dir = tempdir().expect("create RGB multiframe fixture directory");
    let (filename, bytes) =
        fixtures::write_color_multiframe(dir.path()).expect("write RGB multiframe fixture");
    let path = dir.path().join(&filename);
    let from_file = load_dicom_volume(&path).expect("load RGB multiframe file");
    let from_bytes = load_volume_from_bytes(&filename, &bytes).expect("load RGB multiframe bytes");
    let expected_data: Vec<f32> = fixtures::COLOR_MULTIFRAME_RAW
        .iter()
        .map(|&sample| f32::from(sample))
        .collect();

    for volume in [&from_file, &from_bytes] {
        assert_eq!(volume.shape, fixtures::COLOR_MULTIFRAME_SHAPE);
        assert_eq!(volume.channels, 3);
        assert_eq!(volume.data.as_slice(), expected_data.as_slice());
        assert_eq!(volume.pixel_channels(0, 0, 0), &[255.0, 0.0, 0.0]);
        assert_eq!(volume.pixel_channels(1, 1, 1), &[64.0, 64.0, 64.0]);
        let window = WindowLevel::new(-10_000.0, 1.0);
        let expected = [
            (
                0,
                0,
                vec![
                    [255, 0, 0, 255],
                    [0, 255, 0, 255],
                    [0, 0, 255, 255],
                    [255, 255, 255, 255],
                ],
            ),
            (
                1,
                0,
                vec![
                    [255, 0, 0, 255],
                    [0, 255, 0, 255],
                    [0, 255, 255, 255],
                    [255, 0, 255, 255],
                ],
            ),
            (
                2,
                0,
                vec![
                    [255, 0, 0, 255],
                    [0, 0, 255, 255],
                    [0, 255, 255, 255],
                    [255, 255, 0, 255],
                ],
            ),
        ];
        for (axis, index, expected_pixels) in expected {
            assert_slice_pixels(
                volume,
                axis,
                index,
                window,
                NamedColorMap::Hot,
                &expected_pixels,
            );
        }
    }
    assert_eq!(from_file.source.as_deref(), Some(path.as_path()));
    assert_eq!(from_bytes.source, None);
}

#[test]
fn dicom_multiframe_rejects_temporal_organization() {
    let dir = tempdir().expect("create temporal fixture directory");
    let (filename, bytes) = fixtures::write_multiframe(dir.path(), 2, Some(2))
        .expect("write temporal multiframe fixture");
    let path = dir.path().join(&filename);
    let file_error = load_dicom_volume(&path).expect_err("temporal multiframe must reject");
    let byte_error = load_volume_from_bytes(&filename, &bytes)
        .expect_err("temporal multiframe bytes must reject");
    for error in [file_error, byte_error] {
        let diagnostic = format!("{error:#}");
        assert!(
            diagnostic.contains("temporal organization")
                || diagnostic.contains("NumberOfTemporalPositions"),
            "temporal rejection must remain explicit: {diagnostic}"
        );
    }
}

#[test]
fn dicom_multiframe_rejects_declared_frame_count_mismatch() {
    let dir = tempdir().expect("create invalid-count fixture directory");
    // The object writer now guarantees that declared frame counts match the
    // pixel payload, so the fixture writes a consistent two-frame object and
    // rewrites the serialized NumberOfFrames IS value ("2 " -> "3 ") to
    // recreate the mismatch the loader must reject.
    let (filename, mut bytes) = fixtures::write_multiframe(dir.path(), 2, None)
        .expect("write valid-count multiframe fixture");
    let number_of_frames = [0x28u8, 0x00, 0x08, 0x00, b'I', b'S', 0x02, 0x00, b'2', b' '];
    let at = bytes
        .windows(number_of_frames.len())
        .position(|window| window == number_of_frames)
        .expect("serialized NumberOfFrames element");
    bytes[at + number_of_frames.len() - 2] = b'3';
    let error = load_volume_from_bytes(&filename, &bytes)
        .expect_err("declared frame count exceeding pixel data must reject");
    let diagnostic = format!("{error:#}");
    assert!(
        diagnostic.contains("frame 2")
            || diagnostic.contains("expected")
            || diagnostic.contains("pixel"),
        "frame count mismatch must identify the decode failure: {diagnostic}"
    );
}

#[test]
fn spatial_ingress_does_not_treat_a_cine_frame_axis_as_depth() {
    use ritk_dicom::dataset::{DataElement, DicomFile, DicomTag, PrimitiveValue, VR};

    let vector = DicomTag::new(0x0018, 0x1065);
    let scalar = DicomTag::new(0x0018, 0x1063);
    let slice_position = DicomTag::new(0x0020, 0x0032);
    for color in [false, true] {
        for (pointer, timing, refuse) in [
            (vector, Some("0\\17"), true),
            (vector, Some("0"), true),
            (scalar, Some("33.333"), true),
            (scalar, None, true),
            (slice_position, Some("33.333"), false),
        ] {
            let dir = tempdir().expect("create isolated temporal fixture");
            let (filename, _) = if color {
                fixtures::write_color_multiframe(dir.path())
            } else {
                fixtures::write_multiframe(dir.path(), 2, None)
            }
            .expect("write a valid spatial control");
            let path = dir.path().join(&filename);
            let mut object = DicomFile::open(&path).expect("open spatial control");
            object.put(DataElement::new(
                DicomTag::new(0x0028, 0x0009),
                VR::AT,
                PrimitiveValue::from(pointer),
            ));
            if let Some(value) = timing {
                let timing_tag = if pointer == vector { vector } else { scalar };
                object.put_value(timing_tag, VR::DS, value);
            }
            object.write_to_file(&path).expect("encode frame pointer");
            let bytes = std::fs::read(&path).expect("read modified DICOM");
            for result in [
                load_dicom_volume(&path),
                load_volume_from_bytes(&filename, &bytes),
            ] {
                if refuse {
                    let diagnostic = format!("{:#}", result.expect_err("not a spatial volume"));
                    assert!(
                        diagnostic.contains("declares temporal cine"),
                        "{diagnostic}"
                    );
                } else {
                    assert_eq!(result.expect("spatial control must load").shape[0], 2);
                }
            }
        }
    }
}

/// PS3.3 C.8.4.8: an NM Frame Increment Pointer may index frames by time,
/// gate, angle, energy window or detector; only Slice Vector is depth.
#[test]
fn spatial_ingress_opens_nm_frames_as_depth_only_along_the_slice_vector() {
    use ritk_dicom::dataset::{DataElement, DicomFile, DicomTag, PrimitiveValue, VR};

    const NM: &str = "1.2.840.10008.5.1.4.1.1.20";
    let slice = DicomTag::new(0x0054, 0x0080);
    let energy_window = DicomTag::new(0x0054, 0x0010);
    let time_slot = DicomTag::new(0x0054, 0x0070);
    for (axis, values, refuse) in [
        (energy_window, [1_u16, 1], false),
        (energy_window, [1, 2], true),
        (time_slot, [1, 2], true),
    ] {
        let dir = tempdir().expect("create isolated NM fixture");
        let (filename, _) =
            fixtures::write_multiframe(dir.path(), 2, None).expect("write a valid spatial control");
        let path = dir.path().join(&filename);
        let mut object = DicomFile::open(&path).expect("open spatial control");
        object.update_meta(|meta| meta.media_storage_sop_class_uid = NM.to_owned());
        object.put_value(ritk_dicom::tags::SOP_CLASS_UID, VR::UI, NM);
        object.put(DataElement::new(
            DicomTag::new(0x0028, 0x0009),
            VR::AT,
            PrimitiveValue::Tags([axis, slice].into_iter().collect()),
        ));
        object.put(DataElement::new(
            axis,
            VR::US,
            PrimitiveValue::U16(values.into()),
        ));
        object.put(DataElement::new(
            slice,
            VR::US,
            PrimitiveValue::U16([1, 2].into()),
        ));
        object.write_to_file(&path).expect("encode NM frame axes");
        let bytes = std::fs::read(&path).expect("read modified DICOM");
        for result in [
            load_dicom_volume(&path),
            load_volume_from_bytes(&filename, &bytes),
        ] {
            if refuse {
                let diagnostic = format!("{:#}", result.expect_err("not a spatial volume"));
                assert!(diagnostic.contains("varies across frames"), "{diagnostic}");
            } else {
                assert_eq!(result.expect("NM slice stack must load").shape[0], 2);
            }
        }
    }
}

#[test]
fn legacy_ultrasound_without_a_timing_pointer_does_not_fabricate_depth() {
    const COLOR_SC: &[u8] = b"1.2.840.10008.5.1.4.1.1.7.4";
    const SCALAR_SC: &[u8] = b"1.2.840.10008.5.1.4.1.1.7.3";
    const LEGACY_US: &[u8] = b"1.2.840.10008.5.1.4.1.1.3.1";

    for color in [false, true] {
        let dir = tempdir().expect("create legacy ultrasound fixture directory");
        let (filename, bytes) = if color {
            fixtures::write_color_multiframe(dir.path())
        } else {
            fixtures::write_multiframe(dir.path(), 2, None)
        }
        .expect("write native multiframe payload");
        let original = if color { COLOR_SC } else { SCALAR_SC };
        let offsets: Vec<_> = bytes
            .windows(original.len())
            .enumerate()
            .filter_map(|(index, value)| (value == original).then_some(index))
            .collect();
        assert_eq!(
            offsets.len(),
            2,
            "expected dataset and file-meta SOP elements"
        );
        let [meta_uid, dataset_uid] = [offsets[0], offsets[1]];
        let path = dir.path().join(&filename);

        for (legacy_meta, dataset_identity, expected) in [
            (true, Some(LEGACY_US), "no supported spatial frame axis"),
            (true, Some(original), "inconsistent Legacy US SOP Class UID"),
            (
                false,
                Some(LEGACY_US),
                "inconsistent Legacy US SOP Class UID",
            ),
            (true, None, "inconsistent Legacy US SOP Class UID"),
        ] {
            let mut fixture = bytes.clone();
            if legacy_meta {
                fixture[meta_uid..meta_uid + LEGACY_US.len()].copy_from_slice(LEGACY_US);
            }
            if let Some(dataset_identity) = dataset_identity {
                fixture[dataset_uid..dataset_uid + dataset_identity.len()]
                    .copy_from_slice(dataset_identity);
            } else {
                // Explicit VR UI carries an 8-byte header; this dataset
                // element lies outside the length-counted file metadata.
                let start = dataset_uid - 8;
                assert_eq!(&fixture[start..start + 6], &[8, 0, 22, 0, b'U', b'I']);
                let len = usize::from(u16::from_le_bytes([fixture[start + 6], fixture[start + 7]]));
                fixture.drain(start..dataset_uid + len);
            }
            std::fs::write(&path, &fixture).expect("write legacy ultrasound object");
            for result in [
                load_dicom_volume(&path),
                load_volume_from_bytes(&filename, &fixture),
            ] {
                let Err(error) = result else {
                    panic!("legacy cine unexpectedly opened as a volume");
                };
                let diagnostic = format!("{error:#}");
                assert!(diagnostic.contains(expected), "{diagnostic}");
            }
        }
    }
}
