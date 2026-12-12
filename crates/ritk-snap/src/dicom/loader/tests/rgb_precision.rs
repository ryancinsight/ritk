//! Classic RGB series stored precision from Part 10 ingress to the
//! presentation frame (#1311).

use std::path::Path;

use super::super::*;
use crate::presentation::PresentationFrame;
use crate::render::{NamedColorMap, WindowLevel};
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};
use tempfile::tempdir;

/// Every slice is 2 x 2 RGB pixels.
const PIXELS: u16 = 4;

/// Dark 12-bit sample `c` of pixel `p` in slice `s`: `256 + 64(3p + c) + 32s`.
///
/// Every value lies in `256..=992`, so the frame contains neither 0 nor
/// 4095, and a renderer that stretched the frame's own range instead of the
/// declared `0..=4095` would produce different bytes.
fn dark_sample(slice: u16, pixel: u16, channel: u16) -> u16 {
    256 + 64 * (3 * pixel + channel) + 32 * slice
}

/// Write one classic RGB slice and return its name and Part 10 bytes.
fn write_slice(
    root: &Path,
    slice: u16,
    bits_stored: u16,
    sample: impl Fn(u16, u16) -> u16,
) -> (String, Vec<u8>) {
    let mut model = DicomObjectModel::new();
    let sop = format!("2.25.2026121101.{slice}");
    let position = format!("0\\0\\{}", 2 * slice);
    let instance = (slice + 1).to_string();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"),
        (0x0008, 0x0018, "UI", sop.as_str()),
        (0x0008, 0x0060, "CS", "OT"),
        (0x0020, 0x000D, "UI", "2.25.2026121102"),
        (0x0020, 0x000E, "UI", "2.25.2026121103"),
        (0x0020, 0x0013, "IS", instance.as_str()),
        (0x0020, 0x0032, "DS", position.as_str()),
        (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x0028, 0x0004, "CS", "RGB"),
        (0x0028, 0x0030, "DS", "1\\1"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    let bits_allocated = if bits_stored > 8 { 16 } else { 8 };
    for (element, value) in [
        (0x0002, 3_u16),
        (0x0006, 0),
        (0x0010, 2),
        (0x0011, 2),
        (0x0100, bits_allocated),
        (0x0101, bits_stored),
        (0x0102, bits_stored - 1),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    let samples = (0..PIXELS).flat_map(|p| (0..3).map(move |c| (p, c)));
    let (vr, bytes): (&str, Vec<u8>) = if bits_allocated == 8 {
        let bytes = samples.map(|(p, c)| sample(p, c) as u8).collect();
        ("OB", bytes)
    } else {
        let bytes = samples
            .flat_map(|(p, c)| sample(p, c).to_le_bytes())
            .collect();
        ("OW", bytes)
    };
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        vr,
        bytes,
    ));
    let name = format!("{slice}.dcm");
    let path = root.join(&name);
    ritk_io::write_dicom_object(&model, &path).expect("write classic RGB slice");
    (name, std::fs::read(path).expect("read classic RGB slice"))
}

/// Load `root` from the filesystem and the same files as a byte batch.
fn load_both(root: &Path, files: &[(String, Vec<u8>)]) -> [Result<LoadedVolume>; 2] {
    let named: Vec<(String, &[u8])> = files
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.as_slice()))
        .collect();
    [
        load_dicom_volume(root),
        load_dicom_series_from_named_bytes(&named),
    ]
}

/// A dark 12-bit frame maps by the declared range `255 / 4095`, through file
/// and byte ingress, into the frame handed to the host renderer.
#[test]
fn dark_twelve_bit_rgb_series_scales_by_declared_range() {
    let dir = tempdir().expect("create RGB precision directory");
    let files: Vec<_> = (0..2)
        .map(|s| write_slice(dir.path(), s, 12, |p, c| dark_sample(s, p, c)))
        .collect();
    for loaded in load_both(dir.path(), &files) {
        let volume = loaded.expect("dark 12-bit RGB series loads");
        assert_eq!((volume.shape, volume.channels), ([2, 2, 2], 3));
        for slice in 0..2_u16 {
            let frame = PresentationFrame::from_slice(
                &volume,
                0,
                usize::from(slice),
                WindowLevel::new(0.0, 1.0),
                NamedColorMap::Grayscale,
            )
            .expect("render RGB slice");
            let expected: Vec<u8> = (0..PIXELS)
                .flat_map(|p| {
                    let rgb = [0, 1, 2].map(|c| {
                        let scaled = f64::from(dark_sample(slice, p, c)) * 255.0 / 4095.0;
                        scaled.round() as u8
                    });
                    [rgb[0], rgb[1], rgb[2], 255]
                })
                .collect();
            assert_eq!((frame.width(), frame.height()), (2, 2));
            assert_eq!(frame.rgba(), expected.as_slice(), "slice {slice}");
            // 256, 320, 384 and 288, 352, 416 of 4095, not of the frame's range.
            let first = [[16, 20, 24, 255], [18, 22, 26, 255]][usize::from(slice)];
            assert_eq!(&frame.rgba()[..4], &first, "slice {slice}");
        }
    }
}

/// A 12-bit series with a later 8-bit slice is refused rather than showing
/// 8-bit white (255) as 16 on the 12-bit scale.
#[test]
fn mixed_depth_rgb_series_is_rejected_on_both_ingress_paths() {
    let dir = tempdir().expect("create mixed RGB directory");
    let files = vec![
        write_slice(dir.path(), 0, 12, |_, _| 4095),
        write_slice(dir.path(), 1, 8, |_, _| 255),
    ];
    for loaded in load_both(dir.path(), &files) {
        let error = loaded.expect_err("mixed 12-bit and 8-bit RGB must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("declares BitsStored=8, the series declares BitsStored=12"),
            "{message}"
        );
    }
}
