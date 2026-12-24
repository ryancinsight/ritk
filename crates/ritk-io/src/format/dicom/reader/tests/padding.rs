//! Stored padding is marked on decode, keeps its calibrated value unless a
//! fill is chosen, and is not blended by z-resampling.
#![expect(clippy::unwrap_used, reason = "test fixture setup")]

use super::super::resampling::resample_frames_and_padding;
use super::super::DicomReadBudget;
use super::support::*;
use crate::format::dicom::reader::{
    decode_dicom_series, decode_dicom_series_with_policy, scan_dicom_files,
};
use crate::{CtStackPolicy, OutOfFieldFill, PixelPaddingPolicy};
use ritk_codecs::pixel_layout::{PaddingMarkError, StoredPaddingMask};
use ritk_codecs::{
    encode_grayscale_j2k, encode_grayscale_jpeg_ls, encode_rle_lossless_frame, Jpeg2000Encoding,
    PixelSignedness,
};
use ritk_dicom::dataset::{Dataset, FileMetaBuilder, PixelFragments};
use ritk_dicom::TransferSyntaxKind;

fn write_slice(
    path: &std::path::Path,
    signed: bool,
    values: &[i32],
    syntax: &TransferSyntaxKind,
    range_limit: Option<i32>,
) {
    let mut obj = Dataset::new();
    let uid = "2.25.1368.1";
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0016),
        VR::UI,
        PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.2"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from(uid),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0060),
        VR::CS,
        PrimitiveValue::from("CT"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000E),
        VR::UI,
        PrimitiveValue::from("2.25.1368"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000D),
        VR::UI,
        PrimitiveValue::from("2.25.1368.0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0013),
        VR::IS,
        PrimitiveValue::from("1"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0032),
        VR::DS,
        PrimitiveValue::from("0\\0\\0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0037),
        VR::DS,
        PrimitiveValue::from("1\\0\\0\\0\\1\\0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        PrimitiveValue::from(4_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        PrimitiveValue::from(4_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0100),
        VR::US,
        PrimitiveValue::from(16_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0101),
        VR::US,
        PrimitiveValue::from(12_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0102),
        VR::US,
        PrimitiveValue::from(11_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0103),
        VR::US,
        PrimitiveValue::from(u16::from(signed)),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0002),
        VR::US,
        PrimitiveValue::from(1_u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0004),
        VR::CS,
        PrimitiveValue::from("MONOCHROME2"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0030),
        VR::DS,
        PrimitiveValue::from("1\\1"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x1053),
        VR::DS,
        PrimitiveValue::from("1"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x1052),
        VR::DS,
        PrimitiveValue::from("-1024"),
    ));
    let padding_vr = if signed { VR::SS } else { VR::US };
    let padding_value = if signed { -2000_i32 } else { values[0] };
    if signed {
        obj.put_value(DicomTag::new(0x0028, 0x0120), padding_vr, -2000_i16);
    } else {
        obj.put_value(
            DicomTag::new(0x0028, 0x0120),
            padding_vr,
            u16::try_from(padding_value).unwrap(),
        );
        if let Some(limit) = range_limit {
            obj.put_value(
                DicomTag::new(0x0028, 0x0121),
                padding_vr,
                u16::try_from(limit).unwrap(),
            );
        }
    }
    let pixels = DicomTag::new(0x7FE0, 0x0010);
    let words: Vec<i16> = values.iter().map(|&v| i16::try_from(v).unwrap()).collect();
    // JPEG-LS codes the 12-bit two's-complement field; the decoder sign-extends it.
    let codes: Vec<u16> = words.iter().map(|&v| v.cast_unsigned() & 0x0fff).collect();
    let fragment = match syntax {
        TransferSyntaxKind::ExplicitVrLittleEndian => {
            let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
            obj.put(DataElement::new(
                pixels,
                VR::OW,
                PrimitiveValue::from(bytes),
            ));
            None
        }
        TransferSyntaxKind::Jpeg2000Lossless => Some(
            encode_grayscale_j2k(
                values,
                4,
                4,
                12,
                if signed {
                    PixelSignedness::Signed
                } else {
                    PixelSignedness::Unsigned
                },
                Jpeg2000Encoding::Lossless {
                    decomposition_levels: 0,
                },
            )
            .expect("lossless 4x4 JPEG 2000"),
        ),
        TransferSyntaxKind::RleLossless => Some(encode_rle_lossless_frame(&words, 1, 4).unwrap()),
        TransferSyntaxKind::JpegLsLossless => {
            Some(encode_grayscale_jpeg_ls(&codes, 4, 4, 12, 0).unwrap())
        }
        other => unreachable!("fixture syntax {}", other.uid()),
    };
    if let Some(fragment) = fragment {
        obj.put(DataElement::new(
            pixels,
            VR::OB,
            PixelFragments::from_fragments([fragment]),
        ));
    }
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2")
            .media_storage_sop_instance_uid(uid)
            .transfer_syntax(syntax.uid()),
    )
    .expect("file meta")
    .write_to_file(path)
    .expect("write slice");
}

fn assert_marks(signed: bool, syntax: &TransferSyntaxKind) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slice.dcm");
    let values: Vec<i32> = if signed {
        (0..16)
            .map(|index| {
                if matches!(index, 0 | 3 | 12 | 15) {
                    -2000
                } else {
                    100
                }
            })
            .collect()
    } else {
        // 100..=110 is the unsigned padding range. 99 and 200 are tissue.
        vec![
            100, 105, 110, 99, 200, 100, 111, 50, 0, 109, 110, 98, 40, 101, 30, 10,
        ]
    };
    let expected: Vec<bool> = if signed {
        (0..16)
            .map(|index| matches!(index, 0 | 3 | 12 | 15))
            .collect()
    } else {
        values
            .iter()
            .map(|value| (100..=110).contains(value))
            .collect()
    };
    write_slice(&path, signed, &values, syntax, (!signed).then_some(110));
    let series = scan_dicom_files(&[path]).expect("scan");
    let decoded = decode_dicom_series(series.clone(), &DicomReadBudget::DEFAULT).expect("decode");
    let air = CtStackPolicy::default()
        .with_padding(PixelPaddingPolicy::Fill(OutOfFieldFill::ModalityAir));
    let filled = decode_dicom_series_with_policy(series, &DicomReadBudget::DEFAULT, &air)
        .expect("decode with air padding");
    assert_eq!(decoded.shape, [1, 4, 4]);
    assert_eq!(decoded.volume.len(), 16);
    for (index, (&sample, &pad)) in decoded.volume.iter().zip(&expected).enumerate() {
        let calibrated = values[index] as f32 - 1024.0;
        assert_eq!(sample, calibrated, "calibrated sample {index}");
        assert!(sample.is_finite(), "padding stays a finite stored value");
        // Opting in replaces only the marked samples with CT air (#1570).
        let air = if pad { -1000.0 } else { calibrated };
        assert_eq!(filled.volume[index], air, "filled sample {index}");
        assert_eq!(filled.padding.is_padding(index), Some(pad));
        assert_eq!(
            decoded.padding.is_padding(index),
            Some(pad),
            "pixel {index} {} signed={signed}",
            syntax.uid()
        );
    }
    assert_eq!(decoded.padding.is_padding(16), None);
}

#[test]
fn classic_decode_marks_signed_and_unsigned_padding_for_native_and_compressed() {
    for signed in [true, false] {
        for syntax in [
            TransferSyntaxKind::ExplicitVrLittleEndian,
            TransferSyntaxKind::Jpeg2000Lossless,
            TransferSyntaxKind::RleLossless,
            TransferSyntaxKind::JpegLsLossless,
        ] {
            assert_marks(signed, &syntax);
        }
    }
}

#[test]
fn interpolated_planes_keep_a_padded_corner_and_linear_in_fov_samples(
) -> Result<(), PaddingMarkError> {
    // Sources at 0, 1 and 4 mm. Target spacing 1 mm yields five planes, with
    // planes 2 and 3 interpolated across the two-plane gap.
    let frame_len = 4;
    let frames = [
        10.0_f32, 11.0, 12.0, 13.0, // plane 0, in FOV
        50.0, 21.0, 22.0, 23.0, // plane 1, corner 0 is padding
        30.0, 31.0, 32.0, 33.0, // plane 2 at 4 mm
    ];
    let mut source = StoredPaddingMask::new(frames.len());
    source.try_mark(frame_len)?;
    let positions = [0.0_f64, 1.0, 4.0];
    let plain = super::super::geometry::resample_frames_linear(&frames, frame_len, &positions, 1.0);
    let (resampled, padding) =
        resample_frames_and_padding(&frames, frame_len, &positions, 1.0, &source, |_| {})?;
    assert_eq!(resampled.len(), 5 * frame_len);
    for plane in 0..5 {
        for pixel in 0..frame_len {
            let index = plane * frame_len + pixel;
            let padded_corner = pixel == 0 && matches!(plane, 1..=3);
            assert_eq!(
                padding.is_padding(index),
                Some(padded_corner),
                "plane {plane} pixel {pixel}"
            );
            if !padded_corner {
                assert_eq!(
                    resampled[index], plain[index],
                    "in-FOV plane {plane} pixel {pixel}"
                );
            } else if matches!(plane, 2 | 3) {
                let blended = plain[index];
                assert_ne!(resampled[index], blended, "padding must not be blended");
                assert_eq!(resampled[index], 50.0);
            }
        }
    }
    Ok(())
}
