//! Stored-precision consistency tests for the classic RGB series loader.
//!
//! The viewer maps every slice of a series through the one series BitsStored
//! (#1311), so a slice stored at another depth must be refused rather than
//! displayed at the wrong brightness.

use super::tests::{rgb_slice_dataset, write_part10};
use super::*;
use ritk_dicom::dataset::{DataElement, PrimitiveValue, VR};

const EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";
const DIMENSIONS: [u16; 2] = [1, 2];

/// Write one RGB slice of two pixels whose samples are all `value`, stored
/// with `bits_stored` bits in 8- or 16-bit words.
fn write_slice(dir: &Path, slice: u16, bits_stored: u16, value: u16) {
    let uid = format!("2.25.87{bits_stored}0{slice}");
    let mut obj = rgb_slice_dataset(&uid, slice + 1, f64::from(slice) * 2.0, DIMENSIONS, Some(0));
    let bits_allocated = if bits_stored > 8 { 16 } else { 8 };
    for (element, attribute) in [
        (0x0100, bits_allocated),
        (0x0101, bits_stored),
        (0x0102, bits_stored - 1),
    ] {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(attribute),
        ));
    }
    let pixel_data = if bits_allocated == 8 {
        let byte = u8::try_from(value).expect("8-bit sample");
        DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OB,
            PrimitiveValue::from(vec![byte; 6]),
        )
    } else {
        let bytes: Vec<u8> = [value; 6].into_iter().flat_map(u16::to_le_bytes).collect();
        DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OW,
            PrimitiveValue::from(bytes),
        )
    };
    obj.put(pixel_data);
    write_part10(obj, &dir.join(format!("{slice}.dcm")), &uid, EXPLICIT_LE);
}

/// A 12-bit series whose second slice is 8-bit white (255) would display
/// that slice at 255/4095 of full scale; the loader names the slice and
/// both depths instead.
#[test]
fn classic_series_rejects_a_later_slice_with_another_bit_depth() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_slice(dir.path(), 0, 12, 4095);
    write_slice(dir.path(), 1, 8, 255);

    let error = load_color_volume_flat_from_path(dir.path())
        .expect_err("mixed 12-bit and 8-bit RGB slices must be rejected");
    let message = format!("{error:#}");
    assert!(
        message.contains("mixes sample depths")
            && message.contains("1.dcm")
            && message.contains("2.25.87801")
            && message.contains("declares BitsStored=8, the series declares BitsStored=12"),
        "expected a mixed-depth rejection naming the slice, got {message}"
    );
}

/// Consistent 12-bit slices keep their raw stored samples: no rescale to
/// 8 bits and no per-slice normalisation happens in the loader.
#[test]
fn classic_series_with_one_bit_depth_keeps_raw_wide_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_slice(dir.path(), 0, 12, 4095);
    write_slice(dir.path(), 1, 12, 300);

    let (samples, shape, metadata) =
        load_color_volume_flat_from_path(dir.path()).expect("uniform 12-bit RGB series loads");
    assert_eq!(shape, [2, 1, 2, RGB_CHANNELS]);
    assert_eq!(metadata.bits_stored, Some(12));
    assert_eq!(&samples[..6], &[4095.0; 6]);
    assert_eq!(&samples[6..], &[300.0; 6]);
}
