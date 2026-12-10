//! Deterministic, non-patient Part 10 studies shared by loader tests and captures.

use std::path::Path;

use anyhow::{Context, Result};
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};

/// Study shape in depth, row, column order.
pub(crate) const SHAPE: [usize; 3] = [3, 2, 4];
/// Physical voxel pitch in depth, row, column order, in millimetres.
pub(crate) const SPACING: [f64; 3] = [2.0, 1.5, 0.5];
/// First voxel's LPS position, in millimetres.
pub(crate) const ORIGIN: [f64; 3] = [10.0, 20.0, 30.0];
/// Row-major direction matrix whose columns correspond to depth, row, column.
pub(crate) const DIRECTION: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
/// Fixed synthetic series identity; this contains no patient information.
pub(crate) const SERIES_UID: &str = "2.25.20260905001";
/// Stored samples, in spatial order, before the rescale coefficients below.
pub(crate) const SAMPLES: [u8; 24] = [
    0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200,
    210, 220, 230,
];
/// Stored samples per encoded slice, in row-major `[rows, cols]` order.
pub(crate) const SAMPLES_PER_SLICE: usize = SHAPE[1] * SHAPE[2];
/// Rescale slope every synthetic study encodes against its stored samples.
pub(crate) const RESCALE_SLOPE: f32 = 2.0;
/// Rescale intercept every synthetic study encodes against its stored samples.
pub(crate) const RESCALE_INTERCEPT: f32 = -20.0;

/// The displayed `f32` values a stored payload produces under this fixture's
/// rescale coefficients.
///
/// Assertions compare displayed values, so the coefficients are resolved once
/// here rather than re-derived at each assertion site.
pub(crate) fn displayed_samples(stored: &[u8]) -> Vec<f32> {
    stored
        .iter()
        .map(|&raw| RESCALE_SLOPE * f32::from(raw) + RESCALE_INTERCEPT)
        .collect()
}

/// Two-frame scalar multiframe fixture geometry in `[frames, rows, cols]`
/// order. The frame payloads are intentionally distinct so a frame-zero
/// fallback cannot satisfy the viewer assertions.
pub(crate) const MULTIFRAME_SHAPE: [usize; 3] = [2, 2, 2];
pub(crate) const MULTIFRAME_RAW: [u8; 8] = [1, 2, 3, 4, 11, 12, 13, 14];
pub(crate) const MULTIFRAME_SERIES_UID: &str = "2.25.20260905003";

/// Two-frame RGB multi-frame fixture geometry in `[frames, rows, cols]` order.
pub(crate) const COLOR_MULTIFRAME_SHAPE: [usize; 3] = [2, 2, 2];
/// Red, green, blue, white followed by cyan, magenta, yellow, and neutral.
pub(crate) const COLOR_MULTIFRAME_RAW: [u8; 24] = [
    255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 0, 64, 64,
    64,
];

/// Stored signed samples used to exercise modality rescale and grayscale
/// presentation. The loader applies slope `2` and intercept `-10`.
pub(crate) const PRESENTATION_STORED: [i16; 4] = [-10, 0, 10, 20];

/// Write a one-frame signed monochrome Part 10 object with optional VOI
/// function metadata and return its name and exact bytes.
pub(crate) fn write_grayscale_presentation(
    root: &Path,
    photometric: &str,
    voi_function: Option<&str>,
) -> Result<(String, Vec<u8>)> {
    std::fs::create_dir_all(root).context("create grayscale presentation directory")?;
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7.5"),
        (0x0008, 0x0018, "UI", "2.25.20260905005.1"),
        (0x0008, 0x0060, "CS", "CT"),
        (0x0008, 0x0064, "CS", "WSD"),
        (0x0020, 0x000D, "UI", "2.25.20260905006"),
        (0x0020, 0x000E, "UI", "2.25.20260905005"),
        (0x0020, 0x0032, "DS", "0\\0\\0"),
        (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, "CS", "MONOCHROME2"),
        (0x0028, 0x0030, "DS", "1\\1"),
        (0x0018, 0x0050, "DS", "1"),
        (0x0028, 0x1052, "DS", "-10"),
        (0x0028, 0x1053, "DS", "2"),
        (0x0028, 0x1050, "DS", "0"),
        (0x0028, 0x1051, "DS", "40"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    if let Some(function) = voi_function {
        model.insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x1056),
            "CS",
            function,
        ));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 1),
        (0x0011, 4),
        (0x0100, 16),
        (0x0101, 16),
        (0x0102, 15),
        (0x0103, 1),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    let pixels = PRESENTATION_STORED
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect::<Vec<_>>();
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OW",
        pixels,
    ));

    let filename = "grayscale-presentation.dcm".to_owned();
    let path = root.join(&filename);
    ritk_io::write_dicom_object(&model, &path)
        .context("write synthetic grayscale presentation object")?;
    let mut bytes = std::fs::read(&path).context("read synthetic grayscale presentation object")?;
    if photometric != "MONOCHROME2" {
        // The writer now rejects unsupported photometric interpretations, so
        // a requested odd presentation is patched into the serialized CS value
        // to keep producing deliberately undecodable fixtures.
        assert_eq!(
            photometric.len(),
            "MONOCHROME2".len(),
            "patch value must keep the CS element length"
        );
        let needle = b"MONOCHROME2";
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("serialized PhotometricInterpretation value");
        assert_eq!(
            bytes.windows(needle.len()).filter(|w| *w == needle).count(),
            1,
            "PhotometricInterpretation value must be unique in the fixture"
        );
        bytes[at..at + needle.len()].copy_from_slice(photometric.as_bytes());
        std::fs::write(&path, &bytes).context("patch synthetic grayscale presentation object")?;
    }
    Ok((filename, bytes))
}

/// Write one scalar Part 10 multi-frame object and return its name and bytes.
///
/// `declared_frames` deliberately remains a parameter so malformed frame
/// counts can exercise the same scanner and reader path as valid input.
/// `temporal_positions`, when present, emits NumberOfTemporalPositions to
/// verify that the spatial viewer rejects temporal organizations explicitly.
pub(crate) fn write_multiframe(
    root: &Path,
    declared_frames: usize,
    temporal_positions: Option<u16>,
) -> Result<(String, Vec<u8>)> {
    std::fs::create_dir_all(root).context("create synthetic multiframe directory")?;
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7.3"),
        (0x0008, 0x0018, "UI", "2.25.20260905003.1"),
        (0x0008, 0x0060, "CS", "CT"),
        (0x0008, 0x0064, "CS", "WSD"),
        (0x0020, 0x000D, "UI", "2.25.20260905004"),
        (0x0020, 0x000E, "UI", MULTIFRAME_SERIES_UID),
        (0x0020, 0x0032, "DS", "10\\20\\30"),
        (0x0020, 0x0037, "DS", "0\\1\\0\\0\\0\\1"),
        (0x0028, 0x0004, "CS", "MONOCHROME2"),
        (0x0028, 0x0030, "DS", "1.5\\0.5"),
        (0x0018, 0x0050, "DS", "2"),
        (0x0028, 0x1052, "DS", "-10"),
        (0x0028, 0x1053, "DS", "2"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    model.insert(DicomObjectNode::text(
        DicomTag::new(0x0028, 0x0008),
        "IS",
        declared_frames.to_string(),
    ));
    if let Some(positions) = temporal_positions {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0020, 0x0105),
            "US",
            positions,
        ));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 2),
        (0x0011, 2),
        (0x0100, 8),
        (0x0101, 8),
        (0x0102, 7),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OB",
        MULTIFRAME_RAW.to_vec(),
    ));

    let filename = "multiframe.dcm".to_owned();
    let path = root.join(&filename);
    ritk_io::write_dicom_object(&model, &path).context("write synthetic multiframe object")?;
    Ok((
        filename,
        std::fs::read(path).context("read synthetic multiframe object")?,
    ))
}

/// Write a two-frame, interleaved unsigned RGB Part 10 object.
pub(crate) fn write_color_multiframe(root: &Path) -> Result<(String, Vec<u8>)> {
    write_color_frames(root, COLOR_MULTIFRAME_SHAPE[0])
}

pub(crate) fn write_color_frames(root: &Path, frames: usize) -> Result<(String, Vec<u8>)> {
    let sop = if frames == 1 {
        "1.2.840.10008.5.1.4.1.1.7"
    } else {
        "1.2.840.10008.5.1.4.1.1.7.4"
    };
    std::fs::create_dir_all(root).context("create synthetic RGB multiframe directory")?;
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", sop),
        (0x0008, 0x0018, "UI", "2.25.20260905003.1"),
        (0x0008, 0x0060, "CS", "OT"),
        (0x0008, 0x0064, "CS", "WSD"),
        (0x0020, 0x000D, "UI", "2.25.20260905004"),
        (0x0020, 0x000E, "UI", "2.25.20260905003"),
        (0x0020, 0x0032, "DS", "1\\2\\3"),
        (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, "CS", "RGB"),
        (0x0028, 0x0030, "DS", "0.5\\0.25"),
        (0x0018, 0x0050, "DS", "2.0"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    if frames > 1 {
        model.insert(DicomObjectNode::text(
            DicomTag::new(0x0028, 0x0008),
            "IS",
            frames.to_string(),
        ));
    }
    for (element, value) in [
        (0x0002, 3_u16),
        (0x0006, 0_u16),
        (0x0010, 2),
        (0x0011, 2),
        (0x0100, 8),
        (0x0101, 8),
        (0x0102, 7),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OB",
        COLOR_MULTIFRAME_RAW[..frames * 12].to_vec(),
    ));

    let filename = "rgb-multiframe.dcm".to_owned();
    let path = root.join(&filename);
    ritk_io::write_dicom_object(&model, &path).context("write synthetic RGB multiframe object")?;
    Ok((
        filename,
        std::fs::read(path).context("read synthetic RGB multiframe object")?,
    ))
}

/// Write three unsigned, single-frame images and return their Part 10 bytes.
///
/// Filenames, instance numbers, and returned batch order oppose the spatial
/// order so the decoder must sort by ImagePositionPatient. Eight-bit samples
/// use the object writer's OB representation without per-slice quantization.
pub(crate) fn write_study(
    root: &Path,
    modality: &str,
    series_uid: &str,
    samples: &[u8],
) -> Result<Vec<(String, Vec<u8>)>> {
    write_study_with_geometry(
        root,
        modality,
        series_uid,
        samples,
        (Some([1.5, 0.5]), true),
    )
}

/// Write the deterministic study with selected source-geometry fields.
pub(crate) fn write_study_with_geometry(
    root: &Path,
    modality: &str,
    series_uid: &str,
    samples: &[u8],
    geometry: (Option<[f64; 2]>, bool),
) -> Result<Vec<(String, Vec<u8>)>> {
    write_positioned_study(
        root,
        modality,
        series_uid,
        samples,
        geometry,
        [10, 12, 14],
        None,
    )
}

/// Provide independently known patient coordinates and optional Frame of Reference for each instance.
pub(crate) fn write_positioned_study(
    root: &Path,
    modality: &str,
    series_uid: &str,
    samples: &[u8],
    geometry: (Option<[f64; 2]>, bool),
    positions: [i32; 3],
    frame: Option<&str>,
) -> Result<Vec<(String, Vec<u8>)>> {
    write_oriented_study(
        root,
        modality,
        series_uid,
        samples,
        geometry,
        PositionedSlices {
            origins: positions.map(|x| [x, 20, 30]),
            orientation: "0\\1\\0\\0\\0\\1",
            frame,
        },
    )
}

/// Patient-space geometry for three independently encoded single-frame objects.
pub(crate) struct PositionedSlices<'a> {
    pub origins: [[i32; 3]; 3],
    pub orientation: &'a str,
    pub frame: Option<&'a str>,
}

pub(crate) fn write_oriented_study(
    root: &Path,
    modality: &str,
    series_uid: &str,
    samples: &[u8],
    geometry: (Option<[f64; 2]>, bool),
    planes: PositionedSlices<'_>,
) -> Result<Vec<(String, Vec<u8>)>> {
    write_oriented_study_with_windows(
        root, modality, series_uid, samples, geometry, planes, [None; 3],
    )
}

/// Encode optional per-instance VOI pairs in the depth order of the fixture.
pub(crate) fn write_oriented_study_with_windows(
    root: &Path,
    modality: &str,
    series_uid: &str,
    samples: &[u8],
    geometry: (Option<[f64; 2]>, bool),
    planes: PositionedSlices<'_>,
    windows: [Option<(f64, f64)>; 3],
) -> Result<Vec<(String, Vec<u8>)>> {
    let (pixel_spacing, include_positions) = geometry;
    std::fs::create_dir_all(root).context("create synthetic study directory")?;
    assert!(
        samples.len() >= SHAPE[0] * SAMPLES_PER_SLICE,
        "fixture payload must cover every stored slice"
    );
    let mut files = Vec::with_capacity(SHAPE[0]);
    let intercept = RESCALE_INTERCEPT.to_string();
    let slope = RESCALE_SLOPE.to_string();
    for (depth, filename, instance) in [(2_u16, "a.dcm", 1), (1, "b.dcm", 2), (0, "c.dcm", 3)] {
        let mut model = DicomObjectModel::new();
        let sop_uid = format!("{series_uid}.{instance}");
        let [x, y, z] = planes.origins[usize::from(depth)];
        let position = format!("{x}\\{y}\\{z}");
        for (group, element, vr, value) in [
            (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"),
            (0x0008, 0x0018, "UI", sop_uid.as_str()),
            (0x0008, 0x0060, "CS", modality),
            (0x0008, 0x0064, "CS", "WSD"),
            (0x0008, 0x0020, "DA", "20260905"),
            (0x0020, 0x000D, "UI", "2.25.20260905"),
            (0x0020, 0x000E, "UI", series_uid),
            (0x0010, 0x0020, "LO", "RITK-TEST-001"),
            (0x0010, 0x0010, "PN", "FIXTURE^PATIENT"),
            (0x0020, 0x0037, "DS", planes.orientation),
            (0x0028, 0x0004, "CS", "MONOCHROME2"),
            (0x0018, 0x0050, "DS", "2"),
            (0x0028, 0x1052, "DS", intercept.as_str()),
            (0x0028, 0x1053, "DS", slope.as_str()),
        ] {
            model.insert(DicomObjectNode::text(
                DicomTag::new(group, element),
                vr,
                value,
            ));
        }
        if let Some((center, width)) = windows[usize::from(depth)] {
            for (element, value) in [(0x1050, center), (0x1051, width)] {
                model.insert(DicomObjectNode::text(
                    DicomTag::new(0x0028, element),
                    "DS",
                    value.to_string(),
                ));
            }
        }
        if let Some(frame) = planes.frame {
            model.insert(DicomObjectNode::text(
                DicomTag::new(0x0020, 0x0052),
                "UI",
                frame,
            ));
        }
        if include_positions {
            model.insert(DicomObjectNode::text(
                DicomTag::new(0x0020, 0x0032),
                "DS",
                position,
            ));
        }
        if let Some([row, column]) = pixel_spacing {
            model.insert(DicomObjectNode::text(
                DicomTag::new(0x0028, 0x0030),
                "DS",
                format!("{row}\\{column}"),
            ));
        }
        model.insert(DicomObjectNode::text(
            DicomTag::new(0x0020, 0x0013),
            "IS",
            instance.to_string(),
        ));
        for (element, value) in [
            (0x0002, 1_u16),
            (0x0010, 2),
            (0x0011, 4),
            (0x0100, 8),
            (0x0101, 8),
            (0x0102, 7),
            (0x0103, 0),
        ] {
            model.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0028, element),
                "US",
                value,
            ));
        }
        let start = usize::from(depth) * SAMPLES_PER_SLICE;
        model.insert(DicomObjectNode::bytes(
            DicomTag::new(0x7FE0, 0x0010),
            "OB",
            samples[start..start + SAMPLES_PER_SLICE].to_vec(),
        ));
        let filename = format!("{series_uid}_{filename}");
        let path = root.join(&filename);
        ritk_io::write_dicom_object(&model, &path).context("write synthetic Part 10 instance")?;
        files.push((
            filename.to_owned(),
            std::fs::read(path).context("read synthetic Part 10 instance")?,
        ));
    }
    Ok(files)
}
