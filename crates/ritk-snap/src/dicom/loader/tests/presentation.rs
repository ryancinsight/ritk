//! Grayscale presentation: rescale, inversion, and VOI.

use super::super::*;
use tempfile::tempdir;

use super::fixtures;

/// Signed stored samples, modality rescale, preserved VOI metadata, and
/// MONOCHROME1 inversion survive both filesystem and byte-batch ingress.
#[test]
fn dicom_grayscale_presentation_preserves_signed_rescale_and_inversion() {
    use crate::render::{GrayscalePresentation, NamedColorMap, SliceRenderer, WindowLevel};
    use ritk_io::DicomTag;

    let dir = tempdir().expect("create grayscale presentation directory");
    let (filename, bytes) = fixtures::grayscale::write_grayscale_presentation(
        dir.path(),
        "MONOCHROME1",
        Some("LINEAR_EXACT"),
    )
    .expect("write grayscale presentation fixture");
    let path = dir.path().join(&filename);
    let from_file = load_dicom_volume(&path).expect("load grayscale presentation file");
    let from_bytes = load_volume_from_bytes(&filename, &bytes).expect("load grayscale bytes");

    for volume in [&from_file, &from_bytes] {
        assert_eq!(volume.data.as_slice(), &[-30.0, -10.0, 10.0, 30.0]);
        assert_eq!(volume.shape, [1, 1, 4]);
        let metadata = volume.metadata.as_ref().expect("DICOM metadata retained");
        assert_eq!(
            metadata.photometric_interpretation.as_deref(),
            Some("MONOCHROME1")
        );
        let function = metadata.slices[0]
            .preservation
            .object
            .get(DicomTag::new(0x0028, 0x1056))
            .and_then(|node| node.value.as_text());
        assert_eq!(function, Some("LINEAR_EXACT"));

        let presentation = GrayscalePresentation::for_volume(volume)
            .expect("grayscale presentation metadata is admitted");
        assert_eq!(
            presentation.voi_function,
            crate::render::VoiLutFunction::LinearExact
        );
        assert!(presentation.invert);
        let rendered = SliceRenderer::render_rgba(
            volume,
            0,
            0,
            WindowLevel::new(0.0, 40.0),
            NamedColorMap::Grayscale,
        );
        let actual: Vec<[u8; 4]> = rendered
            .pixels()
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]])
            .collect();
        assert_eq!(
            actual,
            [
                [255, 255, 255, 255],
                [191, 191, 191, 255],
                [64, 64, 64, 255],
                [0, 0, 0, 255]
            ]
        );
    }
    assert_eq!(from_file.source.as_deref(), Some(path.as_path()));
    assert_eq!(from_bytes.source, None);
}

#[test]
fn dicom_grayscale_presentation_rejects_unknown_voi_function() {
    let dir = tempdir().expect("create invalid grayscale presentation directory");
    let (filename, bytes) = fixtures::grayscale::write_grayscale_presentation(
        dir.path(),
        "MONOCHROME2",
        Some("POLYNOMIAL"),
    )
    .expect("write invalid grayscale presentation fixture");
    let path = dir.path().join(&filename);
    let file_error = load_dicom_volume(&path).expect_err("unsupported VOI function must reject");
    let byte_error = load_volume_from_bytes(&filename, &bytes)
        .expect_err("unsupported VOI function bytes must reject");
    for error in [file_error, byte_error] {
        let diagnostic = format!("{error:#}");
        assert!(
            diagnostic.contains("POLYNOMIAL"),
            "unsupported function remains visible: {diagnostic}"
        );
    }
}

/// Image pixels follow the loaded data on all three storage axes.
/// This uses an explicit window that preserves the fixture's stored samples.
#[test]
fn dicom_study_renders_independent_grayscale_oracles_on_all_axes() {
    use crate::render::{FrameRenderScratch, NamedColorMap, SliceRenderer, WindowLevel};
    let dir = tempdir().expect("create render fixture directory");
    fixtures::write_study(dir.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
        .expect("write render study");
    let volume = load_dicom_volume(dir.path()).expect("load render study");
    let mut scratch = FrameRenderScratch::default();
    // L=-20, U=490 maps decoded (2*raw-20) to byte raw exactly.
    let window = WindowLevel::new(235.0, 510.0);
    let cases: [(usize, usize, [usize; 2], &[u8]); 3] = [
        (0, 1, [4, 2], &[80, 90, 100, 110, 120, 130, 140, 150]),
        (
            1,
            1,
            [4, 3],
            &[40, 50, 60, 70, 120, 130, 140, 150, 200, 210, 220, 230],
        ),
        (2, 2, [2, 3], &[20, 60, 100, 140, 180, 220]),
    ];
    for (axis, index, size, expected) in cases {
        let allocating =
            SliceRenderer::render_rgba(&volume, axis, index, window, NamedColorMap::Grayscale);
        let scratch_size = SliceRenderer::render_rgba_into(
            &mut scratch,
            &volume,
            axis,
            index,
            window,
            NamedColorMap::Grayscale,
            false,
        );
        assert_eq!(scratch_size, size);
        let scratched = crate::render::RgbaImage::new(scratch_size, scratch.rgba.clone());
        for image in [&allocating, &scratched] {
            assert_eq!(image.size(), size);
            let actual: Vec<[u8; 4]> = image
                .pixels()
                .chunks_exact(4)
                .map(|p| [p[0], p[1], p[2], p[3]])
                .collect();
            let rgba: Vec<[u8; 4]> = expected
                .iter()
                .map(|&value| [value, value, value, 255])
                .collect();
            assert_eq!(actual, rgba, "axis {axis}");
        }
    }
}

#[test]
fn dicom_alternative_voi_lut_does_not_hide_the_authored_window() {
    use crate::render::{GrayscalePresentation, NamedColorMap, SliceRenderer, VoiLutFunction};
    use ritk_io::DicomTag;

    let dir = tempdir().expect("create window and LUT fixture directory");
    let tag = DicomTag::new(0x0028, 0x3010);
    let (name, bytes) = fixtures::grayscale::write_grayscale_presentation_with_extra(
        dir.path(),
        "MONOCHROME2",
        Some("LINEAR_EXACT"),
        [alternative_voi_lut()],
    )
    .expect("write alternative VOI transforms");
    let from_path =
        load_dicom_volume(dir.path().join(&name)).expect("open authored window from disk");
    let from_bytes =
        load_volume_from_bytes(&name, &bytes).expect("open authored window from bytes");
    for volume in [&from_path, &from_bytes] {
        let metadata = volume.metadata.as_ref().expect("DICOM metadata retained");
        let slice = &metadata.slices[0];
        let window = crate::render::grayscale::file_window_for_plane(volume, 0, 0)
            .expect("the default selected plane exposes the authored window");
        assert_eq!([window.center, window.width.get()], [0.0, 40.0]);
        assert!(slice
            .preservation
            .object
            .get(tag)
            .expect("preserved alternate VOI LUT")
            .is_sequence());
        let presentation =
            GrayscalePresentation::for_volume(volume).expect("select authored VOI window");
        assert_eq!(presentation.voi_function, VoiLutFunction::LinearExact);
        let rendered = SliceRenderer::render_rgba(
            volume,
            0,
            0,
            window.window_level(),
            NamedColorMap::Grayscale,
        );
        let actual: Vec<[u8; 4]> = rendered
            .pixels()
            .chunks_exact(4)
            .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
            .collect();
        assert_eq!(
            actual,
            [
                [0, 0, 0, 255],
                [64, 64, 64, 255],
                [191, 191, 191, 255],
                [255, 255, 255, 255]
            ]
        );
    }
}

#[test]
fn dicom_fractional_window_function_selects_window_or_table() {
    use crate::render::{GrayscalePresentation, VoiLutFunction};
    use ritk_io::{DicomObjectNode, DicomTag};

    for (function, expected) in [
        (Some("LINEAR_EXACT"), Some(VoiLutFunction::LinearExact)),
        (Some("LINEAR"), None),
        (None, None),
    ] {
        let dir = tempdir().expect("create fractional window and LUT fixture directory");
        // Use an otherwise-valid LUT; the contrast in admission must be due to
        // the declared function governing the authored 0.6-wide window.
        let (name, bytes) = fixtures::grayscale::write_grayscale_presentation_with_extra(
            dir.path(),
            "MONOCHROME2",
            function,
            [
                alternative_voi_lut(),
                DicomObjectNode::text(DicomTag::new(0x0028, 0x1051), "DS", "0.6"),
            ],
        )
        .expect("write fractional authored alternatives");
        for result in [
            load_dicom_volume(dir.path().join(&name)),
            load_volume_from_bytes(&name, &bytes),
        ] {
            if let Some(expected) = expected {
                let volume = result.expect("LINEAR_EXACT admits positive subunit width");
                let window = crate::render::grayscale::file_window_for_plane(&volume, 0, 0)
                    .expect("the acquired plane selects the subunit window");
                assert_eq!([window.center, window.width.get()], [0.0, 0.6]);
                let presentation = GrayscalePresentation::for_volume(&volume)
                    .expect("resolve fractional source presentation");
                assert_eq!(presentation.voi_function, expected);
                assert_eq!(presentation.apply(window.window_level(), 0.0), 128);
            } else {
                // LINEAR rejects the subunit window, so the table presents the plane.
                let volume = result.expect("the VOI LUT replaces an unusable LINEAR window");
                assert!(crate::render::grayscale::file_window_for_plane(&volume, 0, 0).is_none());
                let table = crate::render::grayscale::file_voi_lut_for_plane(&volume, 0, 0)
                    .expect("the acquired plane selects its table");
                assert_eq!(table.entries(), &[65_535, 0]);
            }
        }
    }
}

fn alternative_voi_lut() -> ritk_io::DicomObjectNode {
    use ritk_io::{DicomObjectNode, DicomSequenceItem, DicomTag};
    DicomObjectNode::sequence(
        DicomTag::new(0x0028, 0x3010),
        "SQ",
        vec![DicomSequenceItem {
            elements: vec![
                DicomObjectNode::bytes(
                    DicomTag::new(0x0028, 0x3002),
                    "US",
                    vec![2, 0, 0, 0, 16, 0],
                ),
                DicomObjectNode::bytes(DicomTag::new(0x0028, 0x3006), "OW", vec![255, 255, 0, 0]),
            ],
        }],
    )
}

#[test]
fn alternate_voi_lut_uses_the_selected_echo_and_acquired_plane_window() {
    use crate::render::{GrayscalePresentation, VoiLutFunction};
    use ritk_io::{DicomObjectNode, DicomStudyCatalog, DicomTag};

    let root = tempdir().expect("create mixed-echo study");
    let scratch = tempdir().expect("create fixture staging directory");
    for (echo, function, width, centers) in [
        (1, "LINEAR_EXACT", "0.6", ["0", "10"]),
        (2, "SIGMOID", "40", ["100", "110"]),
    ] {
        for (z, center) in centers.into_iter().enumerate() {
            let instance = format!("2.25.20261211001.{echo}.{z}");
            let position = format!("0\\0\\{z}");
            let (name, _) = fixtures::grayscale::write_grayscale_presentation_with_extra(
                scratch.path(),
                "MONOCHROME2",
                Some(function),
                [
                    alternative_voi_lut(),
                    DicomObjectNode::text(DicomTag::new(0x0008, 0x0018), "UI", &instance),
                    DicomObjectNode::text(DicomTag::new(0x0018, 0x0086), "IS", echo.to_string()),
                    DicomObjectNode::text(DicomTag::new(0x0020, 0x0032), "DS", &position),
                    DicomObjectNode::text(DicomTag::new(0x0028, 0x1050), "DS", center),
                    DicomObjectNode::text(DicomTag::new(0x0028, 0x1051), "DS", width),
                ],
            )
            .expect("write echo plane with VOI alternatives");
            // Filename order intentionally reverses physical position.
            std::fs::copy(
                scratch.path().join(name),
                root.path().join(format!("echo-{echo}-{}.dcm", 1 - z)),
            )
            .expect("place echo plane in the scanned folder");
        }
    }

    let catalog = DicomStudyCatalog::scan(root.path()).expect("scan actual Part 10 echo instances");
    assert_eq!(catalog.series().len(), 2);
    for (qualifier, function, width, centers) in [
        ("echo 1", VoiLutFunction::LinearExact, 0.6, [0.0, 10.0]),
        ("echo 2", VoiLutFunction::Sigmoid, 40.0, [100.0, 110.0]),
    ] {
        let stack = catalog
            .series()
            .iter()
            .find(|entry| entry.stack_qualifier() == Some(qualifier))
            .expect("catalog keeps both echoes of the same UID distinct");
        let volume = load_volume_from_series_info(stack).expect("load exact stack member list");
        assert_eq!(volume.shape, [2, 1, 4]);
        assert_eq!(
            volume.acquired_planes,
            crate::AcquiredPlanes::SourceInstances
        );
        let presentation =
            GrayscalePresentation::for_volume(&volume).expect("scoped VOI eligibility");
        assert_eq!(presentation.voi_function, function);
        for (plane, center) in centers.into_iter().enumerate() {
            let window = crate::render::grayscale::file_window_for_plane(&volume, 0, plane)
                .expect("selected acquired plane owns a window");
            assert_eq!([window.center, window.width.get()], [center, width]);
            assert_eq!(
                presentation.apply(window.window_level(), f64::from(center)),
                128
            );
        }
        assert!(crate::render::grayscale::file_window_for_plane(&volume, 1, 0).is_none());
    }
}

#[test]
fn gap_resampling_cannot_discard_the_only_supported_voi_transform() {
    use ritk_io::{DicomObjectNode, DicomTag};

    for include_lut in [false, true] {
        let root = tempdir().expect("create nonuniform stack");
        let scratch = tempdir().expect("create fixture staging directory");
        let mut files = Vec::new();
        for z in [6, 1, 5, 0, 2] {
            let uid = format!("2.25.20261211002.{z}");
            let mut extra = vec![
                DicomObjectNode::text(DicomTag::new(0x0008, 0x0018), "UI", uid),
                DicomObjectNode::text(DicomTag::new(0x0020, 0x0032), "DS", format!("0\\0\\{z}")),
            ];
            if include_lut {
                extra.push(alternative_voi_lut());
            }
            let (_, bytes) = fixtures::grayscale::write_grayscale_presentation_with_extra(
                scratch.path(),
                "MONOCHROME2",
                Some("LINEAR_EXACT"),
                extra,
            )
            .expect("write unevenly spaced image");
            let name = format!("image-{z}.dcm");
            std::fs::write(root.path().join(&name), &bytes).expect("place encoded image in study");
            files.push((name, bytes));
        }
        let views: Vec<_> = files
            .iter()
            .map(|(name, bytes)| (name.clone(), bytes.as_slice()))
            .collect();
        for result in [
            load_dicom_volume(root.path()),
            load_dicom_series_from_named_bytes(&views),
        ] {
            if include_lut {
                let diagnostic = result
                    .expect_err("refuse unsupported LUT and unqualified source windows together")
                    .to_string();
                assert!(
                    diagnostic.contains("no qualified acquired-plane mapping"),
                    "{diagnostic}"
                );
            } else {
                let volume = result.expect("ordinary non-LUT study still gap-resamples");
                assert_eq!(volume.shape, [7, 1, 4]);
                assert_eq!(volume.acquired_planes, crate::AcquiredPlanes::Unqualified);
                assert_eq!(
                    volume.reconstructed_slice_label(0, 3),
                    Some("Interpolated slice")
                );
                assert!(crate::render::grayscale::file_window_for_plane(&volume, 0, 3).is_none());
            }
        }
    }
}

/// A VOI LUT with no usable window presents the acquired plane until the
/// user chooses a window, and a reset returns to the table (#1282).
#[test]
fn dicom_voi_lut_presents_a_plane_without_a_usable_window() {
    use crate::render::grayscale::{file_voi_lut_for_plane, SliceVoi};
    use crate::render::{FileWindow, NamedColorMap, SliceRenderer};
    use ritk_io::{DicomObjectNode, DicomSequenceItem, DicomTag};

    // Modality values are -30, -10, 10 and 30. The signed first mapped value
    // -30 is encoded as US 65506; entries rise by 6 for 41 inputs.
    let words: Vec<u16> = (0..41).map(|i| i * 6).collect();
    let table = |data: &[u16]| {
        DicomObjectNode::sequence(
            DicomTag::new(0x0028, 0x3010),
            "SQ",
            vec![DicomSequenceItem {
                elements: vec![
                    DicomObjectNode::bytes(
                        DicomTag::new(0x0028, 0x3002),
                        "US",
                        [41_u16, 65_506, 8]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    ),
                    DicomObjectNode::bytes(
                        DicomTag::new(0x0028, 0x3006),
                        "OW",
                        data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ),
                ],
            }],
        )
    };
    let unusable_width = DicomObjectNode::text(DicomTag::new(0x0028, 0x1051), "DS", "0.5");
    let dir = tempdir().expect("create table fixture directory");
    let (name, bytes) = fixtures::grayscale::write_grayscale_presentation_with_extra(
        dir.path(),
        "MONOCHROME2",
        None,
        [unusable_width.clone(), table(&words)],
    )
    .expect("write VOI LUT image");
    let volume = load_volume_from_bytes(&name, &bytes).expect("open table-only image");
    let lut = file_voi_lut_for_plane(&volume, 0, 0).expect("table presents the plane");
    let mut scratch = crate::render::FrameRenderScratch::default();
    let voi = SliceVoi::Table(&lut);
    SliceRenderer::render_voi_rgba_into(
        &mut scratch,
        &volume,
        (0, 0),
        voi,
        NamedColorMap::Grayscale,
        false,
    );
    let gray: Vec<u8> = scratch.rgba.chunks_exact(4).map(|p| p[0]).collect();
    assert_eq!(gray, [0, 120, 240, 240]);

    let mut app = crate::app::SnapApp::default();
    app.load_volume(volume, String::new());
    assert!(app.followed_file_table(0, 0).is_some());
    assert!(app.presentation_snapshot().voi_table());
    let user = FileWindow::try_new(0.0, 40.0).expect("user window");
    assert!(app.assign_user_window(user));
    assert!(app.followed_file_table(0, 0).is_none());
    assert!(!app.presentation_snapshot().voi_table());
    assert!(app.reset_file_window());
    assert!(app.followed_file_table(0, 0).is_some());

    let short = table(&words[..40]);
    let (name, bytes) = fixtures::grayscale::write_grayscale_presentation_with_extra(
        dir.path(),
        "MONOCHROME2",
        None,
        [unusable_width, short],
    )
    .expect("write short VOI LUT image");
    let error = load_volume_from_bytes(&name, &bytes).expect_err("short table");
    assert!(
        format!("{error:#}").contains("LUT Data holds 40 entries"),
        "{error:#}"
    );

    // Unsigned samples with a negative rescale still give signed modality
    // values, so 65506 still means -30 and modality -10 maps to entry 20.
    let unsigned = DicomObjectNode::with_value(DicomTag::new(0x0028, 0x0103), "US", 0_u16);
    let (name, bytes) = fixtures::grayscale::write_grayscale_presentation_with_extra(
        dir.path(),
        "MONOCHROME2",
        None,
        [
            DicomObjectNode::text(DicomTag::new(0x0028, 0x1051), "DS", "0.5"),
            unsigned,
            table(&words),
        ],
    )
    .expect("write unsigned VOI LUT image");
    let volume = load_volume_from_bytes(&name, &bytes).expect("open unsigned table image");
    let lut = file_voi_lut_for_plane(&volume, 0, 0).expect("unsigned table");
    assert_eq!(lut.first_mapped(), -30);
}
