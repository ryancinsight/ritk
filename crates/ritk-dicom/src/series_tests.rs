//! Stored pixel padding decodes to the modality's air value (#1570).

use super::*;
use crate::dataset::{Dataset, FileMetaBuilder, VR};

const CT_IMAGE: &str = "1.2.840.10008.5.1.4.1.1.2";
const MR_IMAGE: &str = "1.2.840.10008.5.1.4.1.1.4";

/// One 2×2 slice at depth `z` whose first stored sample is the padding value
/// 0 (PS3.3 C.7.5.1.1.2); the others are 10, 20, 30, rescaled by −1024.
fn write_slice(path: &Path, modality: &str, class: &str, z: usize) -> Result<()> {
    let mut obj = Dataset::new();
    for (tag, vr, text) in [
        (SOP_CLASS_UID, VR::UI, class.to_owned()),
        (SOP_INSTANCE_UID, VR::UI, format!("2.25.1570.{z}")),
        (MODALITY, VR::CS, modality.to_owned()),
        (STUDY_INSTANCE_UID, VR::UI, "2.25.1570.0".to_owned()),
        (SERIES_INSTANCE_UID, VR::UI, "2.25.1570.1".to_owned()),
        (FRAME, VR::UI, "2.25.1570.2".to_owned()),
        (IMAGE_POSITION_PATIENT, VR::DS, format!("0\\0\\{z}")),
        (
            IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            "1\\0\\0\\0\\1\\0".to_owned(),
        ),
        (PIXEL_SPACING, VR::DS, "1\\1".to_owned()),
        (PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2".to_owned()),
        (RESCALE_SLOPE, VR::DS, "1".to_owned()),
        (RESCALE_INTERCEPT, VR::DS, "-1024".to_owned()),
    ] {
        obj.put_value(tag, vr, text.as_str());
    }
    for (tag, value) in [
        (ROWS, 2_u16),
        (COLUMNS, 2),
        (BITS_ALLOCATED, 16),
        (BITS_STORED, 12),
        (DicomTag::new(0x0028, 0x0102), 11),
        (PIXEL_REPRESENTATION, 0),
        (SAMPLES_PER_PIXEL, 1),
        (DicomTag::new(0x0028, 0x0120), 0),
    ] {
        obj.put_value(tag, VR::US, value);
    }
    let words: Vec<u8> = [0_u16, 10, 20, 30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    obj.put_value(DicomTag::new(0x7FE0, 0x0010), VR::OW, words);
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(class)
            .media_storage_sop_instance_uid(format!("2.25.1570.{z}"))
            .transfer_syntax(TransferSyntaxKind::ExplicitVrLittleEndian.uid()),
    )?
    .write_to_file(path)?;
    Ok(())
}

fn decode(modality: &str, class: &str) -> Result<Vec<f32>> {
    let dir = tempfile::tempdir()?;
    let paths: Vec<PathBuf> = (0..2)
        .map(|z| {
            let path = dir.path().join(format!("{z}.dcm"));
            write_slice(&path, modality, class, z).map(|()| path)
        })
        .collect::<Result<_>>()?;
    let key = SeriesKey::inspect(&paths[0])?;
    Ok(read_series(&key, &paths, 64)?.samples)
}

#[test]
fn ct_padding_is_hounsfield_air_and_mr_padding_is_zero() -> Result<()> {
    // Samples are stored [column, row, slice] with the slice contiguous, so
    // the padded (row 0, column 0) pixel of both slices is samples 0 and 1.
    // Row 1, column 0 (stored 20), row 0, column 1 (10) and row 1, column 1
    // (30) follow, each less 1024.
    let tissue = [-1004., -1004., -1014., -1014., -994., -994.];
    for (modality, class, air) in [("CT", CT_IMAGE, -1000.), ("MR", MR_IMAGE, 0.)] {
        let samples = decode(modality, class)?;
        assert_eq!(samples[..2], [air, air], "{modality}");
        assert_eq!(samples[2..], tissue, "{modality}");
    }
    Ok(())
}
