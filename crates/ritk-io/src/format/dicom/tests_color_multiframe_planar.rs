//! Native PlanarConfiguration tests for the RGB multi-frame loader (#1373).

use super::tests::{multiframe_dataset, write_multiframe_object};
use super::*;
use ritk_dicom::dataset::{DataElement, PrimitiveValue, VR};

const EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";
const FRAMES: u16 = 3;
/// Rows x columns of every frame: six pixels, so a wrong plane stride cannot
/// coincide with the right one.
const DIMENSIONS: [u16; 2] = [2, 3];
const PIXELS: u16 = 6;

/// Sample generator: `(frame, pixel, channel) -> stored value`.
type Sample = fn(u16, u16, u16) -> u16;

/// 8-bit sample `c` of pixel `p` in frame `f`: `100f + 10p + c + 1`.
fn narrow(frame: u16, pixel: u16, channel: u16) -> u16 {
    100 * frame + 10 * pixel + channel + 1
}

/// 16-bit sample: `(3f + c + 7) << 12 | (17p + c)`, distinct high and low
/// bytes with the top bit set for the later frames.
fn sixteen(frame: u16, pixel: u16, channel: u16) -> u16 {
    ((3 * frame + channel + 7) << 12) | (17 * pixel + channel)
}

/// 12-bit sample: `(3f + c + 7) << 8 | (17p + c)`, below 4096.
fn twelve(frame: u16, pixel: u16, channel: u16) -> u16 {
    ((3 * frame + channel + 7) << 8) | (17 * pixel + channel)
}

/// Every frame interleaved (`planar = 0`) or color-by-plane (`planar = 1`).
fn frames(sample: Sample, planar: u16) -> Vec<u16> {
    (0..FRAMES)
        .flat_map(|f| {
            (0..PIXELS * 3).map(move |i| {
                let (pixel, channel) = if planar == 1 {
                    (i % PIXELS, i / PIXELS)
                } else {
                    (i / 3, i % 3)
                };
                sample(f, pixel, channel)
            })
        })
        .collect()
}

/// Write a three-frame native RGB object with `bits_stored` stored bits.
fn write_native(path: &Path, sample: Sample, planar: u16, bits_stored: u16) {
    let mut obj = multiframe_dataset(3, "RGB", Some(planar), DIMENSIONS);
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0008),
        VR::IS,
        PrimitiveValue::from(FRAMES.to_string()),
    ));
    let samples = frames(sample, planar);
    let (bits_allocated, pixel_data) = if bits_stored == 8 {
        let bytes = samples.into_iter().map(|v| v as u8).collect::<Vec<_>>();
        (
            8,
            DataElement::new(
                DicomTag::new(0x7FE0, 0x0010),
                VR::OB,
                PrimitiveValue::from(bytes),
            ),
        )
    } else {
        let bytes = samples
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        (
            16,
            DataElement::new(
                DicomTag::new(0x7FE0, 0x0010),
                VR::OW,
                PrimitiveValue::from(bytes),
            ),
        )
    };
    for (element, value) in [
        (0x0100, bits_allocated),
        (0x0101, bits_stored),
        (0x0102, bits_stored - 1),
    ] {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(value),
        ));
    }
    obj.put(pixel_data);
    write_multiframe_object(obj, path, EXPLICIT_LE);
}

fn load_native(sample: Sample, planar: u16, bits_stored: u16) -> ColorMultiFrameVolume {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(format!("rgb_{bits_stored}_{planar}.dcm"));
    write_native(&path, sample, planar, bits_stored);
    load_color_multiframe_flat(&path).unwrap_or_else(|error| {
        panic!("BitsStored={bits_stored} PlanarConfiguration={planar}: {error:#}")
    })
}

/// A three-frame native color-by-plane object loads to the exact
/// interleaved samples of its PlanarConfiguration=0 encoding, for 8, 12 and
/// 16 stored bits.
#[test]
fn native_color_by_plane_three_frames_match_interleaved() {
    for (sample, bits_stored) in [(narrow as Sample, 8), (twelve, 12), (sixteen, 16)] {
        let interleaved = load_native(sample, 0, bits_stored);
        let planar = load_native(sample, 1, bits_stored);
        let expected: Vec<f32> = frames(sample, 0).into_iter().map(f32::from).collect();
        assert_eq!(interleaved.shape, [3, 2, 3, 3], "BitsStored={bits_stored}");
        assert_eq!(planar.shape, interleaved.shape, "BitsStored={bits_stored}");
        assert_eq!(interleaved.data, expected, "BitsStored={bits_stored}");
        assert_eq!(planar.data, interleaved.data, "BitsStored={bits_stored}");
    }
}

/// Pin the formulas to literal values: the first two pixels of frame 0 and
/// the last pixel of frame 2, decoded from the color-by-plane encoding.
#[test]
fn native_color_by_plane_three_frames_yield_literal_samples() {
    let cases: [(Sample, u16, [f32; 9]); 3] = [
        (
            narrow,
            8,
            [1.0, 2.0, 3.0, 11.0, 12.0, 13.0, 251.0, 252.0, 253.0],
        ),
        (
            twelve,
            12,
            [
                1792.0, 2049.0, 2306.0, 1809.0, 2066.0, 2323.0, 3413.0, 3670.0, 3927.0,
            ],
        ),
        (
            sixteen,
            16,
            [
                28672.0, 32769.0, 36866.0, 28689.0, 32786.0, 36883.0, 53333.0, 57430.0, 61527.0,
            ],
        ),
    ];
    for (sample, bits_stored, literal) in cases {
        let volume = load_native(sample, 1, bits_stored);
        assert_eq!(volume.data.len(), 54, "BitsStored={bits_stored}");
        assert_eq!(&volume.data[..6], &literal[..6], "BitsStored={bits_stored}");
        assert_eq!(
            &volume.data[51..],
            &literal[6..],
            "BitsStored={bits_stored}"
        );
    }
}
