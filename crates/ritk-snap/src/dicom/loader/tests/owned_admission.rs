//! Additional format dispatch through the ownership-moving browser loader.

use super::super::dicom_load::load_volume_from_borrowed_series;
use anyhow::{Context, Result};
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};
use tracing_subscriber::fmt::format::FmtSpan;

fn trace_scope() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

fn single_frame_rgb(directory: &std::path::Path) -> Result<Box<[u8]>> {
    let mut model = DicomObjectModel::new();
    for (group, tag, vr, value) in [
        (8, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7"),
        (8, 0x0018, "UI", "2.25.2026121001"),
        (8, 0x0060, "CS", "OT"),
        (0x20, 0x000D, "UI", "2.25.2026121002"),
        (0x20, 0x000E, "UI", "2.25.2026121003"),
        (0x20, 0x0032, "DS", "1\\2\\3"),
        (0x20, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
        (0x28, 0x0004, "CS", "RGB"),
        (0x28, 0x0030, "DS", "2\\3"),
        (0x18, 0x0050, "DS", "4"),
    ] {
        model.insert(DicomObjectNode::text(DicomTag::new(group, tag), vr, value));
    }
    for (tag, value) in [
        (0x0002, 3_u16),
        (0x0006, 0),
        (0x0010, 1),
        (0x0011, 2),
        (0x0100, 8),
        (0x0101, 8),
        (0x0102, 7),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x28, tag),
            "US",
            value,
        ));
    }
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OB",
        vec![1, 2, 3, 153, 211, 255],
    ));
    let path = directory.join("rgb-image.dcm");
    ritk_io::write_dicom_object(&model, &path)?;
    Ok(std::fs::read(path)?.into_boxed_slice())
}

#[test]
fn owned_admission_dispatches_direct_rgb_without_consuming_catalog_bytes() -> Result<()> {
    let _trace = trace_scope();
    let (scan, pointer) = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let directory = tempfile::tempdir()?;
        let bytes = single_frame_rgb(directory.path())?;
        let pointer = bytes.as_ptr();
        let scan = ritk_io::scan_dicom_part10_catalog_owned([("rgb-image.dcm".to_owned(), bytes)])?
            .pop()
            .context("RGB catalog entry")?;
        Ok((scan, pointer))
    })?;
    let loaded = tracing::info_span!("act").in_scope(|| load_volume_from_borrowed_series(&scan))?;
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(loaded.channels, 3);
        assert_eq!(loaded.shape, [1, 1, 2]);
        assert_eq!(loaded.data.as_slice(), &[1., 2., 3., 153., 211., 255.]);
        assert_eq!(loaded.origin, [1.0, 2.0, 3.0]);
        assert!(loaded.metadata.as_ref().expect("metadata").slices[0]
            .part10_bytes
            .is_none());
        let encoded = scan.metadata.slices[0]
            .part10_bytes
            .as_ref()
            .expect("source");
        assert_eq!(encoded.as_ptr(), pointer);
        assert_eq!(encoded.capacity(), encoded.len());
    });
    Ok(())
}

#[test]
fn owned_admission_dispatches_enhanced_pet_concatenation_and_keeps_all_gates() -> Result<()> {
    let _trace = trace_scope();
    let scan = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let directory = tempfile::tempdir()?;
        let [first, last] = ritk_io::write_dynamic_gated_pet_concatenation(directory.path());
        let files = [
            (
                "second.dcm".to_owned(),
                std::fs::read(last)?.into_boxed_slice(),
            ),
            (
                "first.dcm".to_owned(),
                std::fs::read(first)?.into_boxed_slice(),
            ),
        ];
        ritk_io::scan_dicom_part10_catalog_owned(files)?
            .pop()
            .context("PET catalog entry")
    })?;
    let mut volume =
        tracing::info_span!("act").in_scope(|| load_volume_from_borrowed_series(&scan))?;
    tracing::info_span!("assert").in_scope(|| -> Result<()> {
        assert_eq!(volume.shape, [2, 1, 1]);
        let metadata = volume.metadata.as_ref().context("PET metadata retained")?;
        let gate = metadata
            .enhanced_pet_selection
            .as_ref()
            .context("PET gate selection")?;
        assert_eq!(gate.volumes().len(), 4);
        assert!(metadata
            .slices
            .iter()
            .all(|slice| slice.part10_bytes.is_none()));
        assert_eq!(scan.metadata.slices.len(), 2);
        assert!(scan
            .metadata
            .slices
            .iter()
            .all(|slice| slice.part10_bytes.is_some()));
        volume
            .select_enhanced_pet_volume(3)
            .context("last gate selectable")?;
        assert_eq!(volume.data.as_slice(), &[2., 3.]);
        Ok(())
    })?;
    Ok(())
}
