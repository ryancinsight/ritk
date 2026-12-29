//! Enhanced multiframe Pixel Padding is marked on stored values, as for classic slices (#1305).

use super::*;
use crate::{CtStackPolicy, OutOfFieldFill, PixelPaddingPolicy};
use ritk_dicom::TransferSyntaxKind;

/// Opt in to replacing stored padding with the modality's air (#1570).
pub(super) fn air_padding() -> CtStackPolicy {
    CtStackPolicy::default().with_padding(PixelPaddingPolicy::Fill(OutOfFieldFill::ModalityAir))
}

const ENHANCED_CT_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.2.1";

fn write_enhanced_ct(path: &std::path::Path, signed: bool, limit: Option<i32>, values: &[i32]) {
    write_enhanced_ct_dataset(path, enhanced_ct(signed, limit, values));
}

/// Two 2×4 Enhanced CT frames of `values`, rescaled by −1024, with Pixel
/// Padding Value −2000 (signed) or 100 (unsigned) and an optional limit.
pub(super) fn enhanced_ct(signed: bool, limit: Option<i32>, values: &[i32]) -> Dataset {
    let mut obj = Dataset::new();
    for (tag, vr, value) in [
        (
            DicomTag::new(0x0008, 0x0016),
            VR::UI,
            ENHANCED_CT_IMAGE_STORAGE,
        ),
        (DicomTag::new(0x0008, 0x0018), VR::UI, "2.25.1305.2"),
        (DicomTag::new(0x0008, 0x0060), VR::CS, "CT"),
        (DicomTag::new(0x0028, 0x0004), VR::CS, "MONOCHROME2"),
        (DicomTag::new(0x0028, 0x0008), VR::IS, "2"),
        (DicomTag::new(0x0028, 0x1052), VR::DS, "-1024"),
        (DicomTag::new(0x0028, 0x1053), VR::DS, "1"),
    ] {
        obj.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 2),
        (0x0011, 4),
        (0x0100, 16),
        (0x0101, 12),
        (0x0102, 11),
        (0x0103, u16::from(signed)),
    ] {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(value),
        ));
    }
    let padding_value = if signed { -2000 } else { 100 };
    for (element, value) in [(0x0120, Some(padding_value)), (0x0121, limit)] {
        let Some(value) = value else { continue };
        let tag = DicomTag::new(0x0028, element);
        if signed {
            obj.put_value(tag, VR::SS, i16::try_from(value).expect("SS endpoint"));
        } else {
            obj.put_value(tag, VR::US, u16::try_from(value).expect("US endpoint"));
        }
    }
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| i16::try_from(*value).expect("12-bit sample").to_le_bytes())
        .collect();
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OW,
        PrimitiveValue::from(bytes),
    ));
    obj
}

pub(super) fn write_enhanced_ct_dataset(path: &std::path::Path, obj: Dataset) {
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(ENHANCED_CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("2.25.1305.2")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )
    .expect("file meta")
    .write_to_file(path)
    .expect("write Enhanced CT");
}

#[test]
fn enhanced_ct_marks_signed_and_unsigned_padding_with_and_without_a_range_limit() {
    for signed in [true, false] {
        for limited in [false, true] {
            // Two 2x4 frames. Signed padding is -2000 (to -1990 with a limit);
            // unsigned padding is 100 (to 110 with a limit). The other samples
            // are tissue, including values whose rescaled HU equals a padding code.
            let (values, range) = if signed {
                (
                    vec![
                        -2000, 0, -1995, 924, -1990, -1989, 5, -2001, //
                        7, -2000, 8, -1024, 9, -1991, 10, -976,
                    ],
                    if limited {
                        -2000..=-1990
                    } else {
                        -2000..=-2000
                    },
                )
            } else {
                (
                    vec![
                        100, 105, 110, 99, 200, 1124, 111, 50, //
                        0, 109, 1134, 98, 40, 101, 30, 100,
                    ],
                    if limited { 100..=110 } else { 100..=100 },
                )
            };
            let limit = limited.then(|| *range.end());
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("enhanced-ct.dcm");
            write_enhanced_ct(&path, signed, limit, &values);

            let volume = load_dicom_multiframe_flat(&path).expect("load Enhanced CT");
            let filled = crate::load_dicom_multiframe_flat_with_policy(&path, &air_padding())
                .expect("load Enhanced CT with air padding");
            assert_eq!(volume.shape, [2, 2, 4]);
            for (index, (&sample, &stored)) in volume.data.iter().zip(&values).enumerate() {
                let case = format!("signed={signed} limited={limited} voxel {index}");
                let padded = range.contains(&stored);
                let calibrated = stored as f32 - 1024.0;
                assert_eq!(sample, calibrated, "calibrated {case}");
                let air = if padded { -1000.0 } else { calibrated };
                assert_eq!(filled.data[index], air, "filled {case}");
                assert_eq!(volume.padding.is_padding(index), Some(padded), "{case}");
                assert_eq!(filled.padding.is_padding(index), Some(padded), "{case}");
            }
            assert_eq!(volume.padding.is_padding(values.len()), None);
        }
    }
}

#[test]
fn enhanced_ct_without_padding_attributes_marks_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("enhanced-ct.dcm");
    let image = native_image(vec![100.0; 16], [2, 2, 4], [0.0; 3], [1.0; 3]);
    write_dicom_multiframe_native(&path, &image).expect("write");
    let volume = load_dicom_multiframe_flat(&path).expect("load");
    assert!(volume.padding.is_empty());
    assert_eq!(volume.padding.is_padding(15), Some(false));
}

/// Write a one-frame 2x2 Enhanced PET, LUT-mapped to SUVbw, in `syntax`.
fn write_compressed_enhanced_pet(path: &std::path::Path, syntax: &TransferSyntaxKind) {
    use super::super::test_fixture::{item_with_items, mapping};
    const ENHANCED_PET_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.130";
    let mut obj = Dataset::new();
    for (tag, vr, value) in [
        (DicomTag::new(8, 0x0016), VR::UI, ENHANCED_PET_IMAGE_STORAGE),
        (DicomTag::new(8, 0x0018), VR::UI, "2.25.1541.1"),
        (DicomTag::new(8, 0x0060), VR::CS, "PT"),
        (DicomTag::new(0x20, 0x0d), VR::UI, "2.25.1541"),
        (DicomTag::new(0x20, 0x0e), VR::UI, "2.25.1541.2"),
        (DicomTag::new(0x28, 0x0004), VR::CS, "MONOCHROME2"),
        (DicomTag::new(0x28, 8), VR::IS, "1"),
        (DicomTag::new(0x28, 0x1052), VR::DS, "11"),
        (DicomTag::new(0x28, 0x1053), VR::DS, "7"),
    ] {
        obj.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    }
    for (element, value) in [
        (2, 1_u16),
        (0x10, 2),
        (0x11, 2),
        (0x0100, 16),
        (0x0101, 12),
        (0x0102, 11),
        (0x0103, 0),
        (0x0120, 3),
    ] {
        obj.put(DataElement::new(
            DicomTag::new(0x28, element),
            VR::US,
            PrimitiveValue::from(value),
        ));
    }
    let stored = [1_u16, 2, 3, 4];
    let fragment = match syntax {
        TransferSyntaxKind::RleLossless => ritk_codecs::encode_rle_lossless_frame(&stored, 1, 2),
        TransferSyntaxKind::JpegLsLossless => {
            ritk_codecs::encode_grayscale_jpeg_ls(&stored, 2, 2, 12, 0).map_err(Into::into)
        }
        other => unreachable!("fixture syntax {}", other.uid()),
    }
    .expect("encode Enhanced PET frame");
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        ritk_dicom::dataset::PixelFragments::from_fragments([fragment]),
    ));
    let mut frame = Dataset::new();
    item_with_items(
        &mut frame,
        DicomTag::new(0x40, 0x9096),
        vec![mapping("{SUVbw}g/ml", Some(vec![0.5, 1.5, 2.5, 3.5]))],
    );
    item_with_items(&mut obj, DicomTag::new(0x5200, 0x9230), vec![frame]);
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(ENHANCED_PET_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("2.25.1541.1")
            .transfer_syntax(syntax.uid()),
    )
    .expect("file meta")
    .write_to_file(path)
    .expect("write Enhanced PET");
}

#[test]
fn compressed_enhanced_pet_padding_is_marked_and_withholds_suv() {
    use aequitas::systems::si::units::GramPerCubicCentimeter;
    for syntax in [
        TransferSyntaxKind::RleLossless,
        TransferSyntaxKind::JpegLsLossless,
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("enhanced-pet.dcm");
        write_compressed_enhanced_pet(&path, &syntax);
        let volume = load_dicom_multiframe_flat(&path).expect("load Enhanced PET");
        let case = syntax.uid();
        // Stored 1..=4 calibrate to 7 * stored + 11; stored 3 is padding.
        assert_eq!(volume.data, [18.0, 25.0, 32.0, 39.0], "{case}");
        // Opting in fills it with PET's air, 0; a Hounsfield fill is CT-only.
        let filled = crate::load_dicom_multiframe_flat_with_policy(&path, &air_padding())
            .expect("load Enhanced PET with air padding");
        assert_eq!(filled.data, [18.0, 25.0, 0.0, 39.0], "{case}");
        let hu = PixelPaddingPolicy::Fill(OutOfFieldFill::Hounsfield(crate::ct_air()));
        let rejected = crate::load_dicom_multiframe_flat_with_policy(
            &path,
            &CtStackPolicy::default().with_padding(hu),
        );
        assert!(
            rejected.is_err_and(|e| e.to_string().contains("only to CT")),
            "{case}"
        );
        let marks: Vec<_> = (0..4).map(|i| volume.padding.is_padding(i)).collect();
        assert_eq!(
            marks,
            [Some(false), Some(false), Some(true), Some(false)],
            "{case}"
        );
        let suv = volume.suv_bw.expect("quantitative samples");
        let value = |i| suv.at(i).map(|v| v.in_unit::<GramPerCubicCentimeter>());
        assert_eq!(
            [value(0), value(1), value(2), value(3)],
            [Some(0.5), Some(1.5), None, Some(3.5)],
            "{case}"
        );
    }
}

#[test]
fn retained_pet_selection_budgets_the_mask_and_preserves_stored_membership() -> anyhow::Result<()> {
    use tracing_subscriber::fmt::format::FmtSpan;
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    for syntax in [
        TransferSyntaxKind::RleLossless,
        TransferSyntaxKind::JpegLsLossless,
    ] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("quantitative.dcm");
        let members = tracing::info_span!("arrange")
            .in_scope(|| {
                write_compressed_enhanced_pet(&path, &syntax);
                crate::scan_dicom_path(&path)
            })?
            .metadata
            .slices;
        let decode = |bytes| {
            let b = crate::DicomReadBudget::DEFAULT;
            let budget =
                crate::DicomReadBudget::try_new(b.parser(), b.max_retained_bytes(), bytes)?;
            crate::EnhancedPetSelection::from_instances(&members, &budget)
        };
        // Four display and four SUV samples plus one packed 64-bit word.
        let payload = 8 * size_of::<f32>() + size_of::<u64>();
        let act = tracing::info_span!("act").entered();
        let rejected = decode(payload - 1).expect_err("one byte short");
        let mut phase = decode(payload)?;
        let invalid = phase.select(1).is_none();
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert!(
            format!("{rejected:#}").contains("decoded volume exceeds budget"),
            "{rejected:#}"
        );
        assert!(invalid);
        assert_eq!(phase.selected_index(), 0);
        let padding = phase.selected_padding();
        assert_eq!(
            [0, 1, 2, 3].map(|i| padding.is_padding(i)),
            [Some(false), Some(false), Some(true), Some(false)]
        );
        let samples = phase.volumes()[0]
            .data
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| (padding.is_padding(i) == Some(false)).then_some(x));
        assert_eq!(samples.sum::<f32>(), 82.);
    }
    Ok(())
}
