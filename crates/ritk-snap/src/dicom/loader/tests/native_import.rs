//! Compatibility import must use the normal scalar, RGB and multiframe loaders.

use super::{assert_study, fixtures};
use crate::dicom::loader::{
    load_dicom_series_from_named_bytes, load_volume_from_path, load_volume_from_series_uid,
    scan_folder_for_series,
};
use anyhow::{Context, Result};
use ritk_dicom::{dataset::DicomFile, ParseBudget, TransferSyntaxKind};
use ritk_io::format::dicom::DicomSourceFraming;

fn native(bytes: &[u8], syntax: &TransferSyntaxKind) -> Result<Vec<u8>> {
    let object = DicomFile::parse(bytes.to_vec().into(), &ParseBudget::DEFAULT)?;
    let mut wire = Vec::new();
    object.write_dataset(&mut wire, syntax)?;
    Ok(wire)
}

#[test]
fn native_import_preserves_geometry_and_source_framing_in_every_host() -> Result<()> {
    let root = tempfile::tempdir()?;
    let entries =
        fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)?;
    let encodings = [
        TransferSyntaxKind::ImplicitVrLittleEndian,
        TransferSyntaxKind::ExplicitVrLittleEndian,
        TransferSyntaxKind::ExplicitVrBigEndian,
    ];
    let mut inputs = Vec::new();
    for ((old, bytes), syntax) in entries.iter().zip(&encodings) {
        let bare = native(bytes, syntax)?;
        // Exercise extensionless file recognition as well as known extensions.
        let name = old.trim_end_matches(".dcm").to_owned();
        let path = root.path().join(&name);
        std::fs::remove_file(root.path().join(old))?;
        std::fs::write(&path, &bare)?;
        inputs.push((name, bare));
    }
    std::fs::write(root.path().join("notes.txt"), b"not DICOM")?;
    let tree = scan_folder_for_series(root.path())?;
    assert_eq!(tree.total_series(), 1);
    let volume = load_volume_from_series_uid(root.path(), fixtures::SERIES_UID)?;
    assert_study(&volume, "CT");
    let selected = load_volume_from_path(root.path().join(&inputs[0].0))?;
    assert_study(&selected, "CT");

    let named: Vec<_> = inputs
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.as_slice()))
        .collect();
    let dropped = load_dicom_series_from_named_bytes(&named)?;
    assert_study(&dropped, "CT");
    let scan = ritk_io::scan_dicom_import_catalog_owned(
        inputs
            .iter()
            .map(|(name, bytes)| (name.clone(), bytes.clone().into_boxed_slice())),
    )?
    .pop()
    .context("one recovered acquisition")?;

    for slice in &scan.metadata.slices {
        let name = slice.path.to_str().context("synthetic filename")?;
        let source = inputs
            .iter()
            .find(|(candidate, _)| candidate == name)
            .context("source member")?;
        let retained = slice.part10_bytes.as_ref().context("retained envelope")?;
        assert_eq!(&retained[128..132], b"DICM");
        assert!(
            retained.ends_with(&source.1),
            "dataset bytes must be untouched"
        );
        assert_eq!(
            slice.preservation.source_framing,
            DicomSourceFraming::ReconstructedPart10
        );
        assert_eq!(std::fs::read(root.path().join(name))?, source.1);
    }
    let from_catalog = super::super::dicom_load::load_volume_from_borrowed_series(&scan)?;
    assert_study(&from_catalog, "CT");
    for image in [&volume, &selected, &dropped, &from_catalog] {
        let metadata = image.metadata.as_ref().context("retained metadata")?;
        assert!(metadata.slices.iter().all(|slice| {
            slice.preservation.source_framing == DicomSourceFraming::ReconstructedPart10
                && slice.part10_bytes.is_none()
        }));
        assert!(image
            .load_status("Loaded".into())
            .contains("3 source instance(s)"));
    }
    // Explicit Part 10 consumers do not silently change their input contract.
    let strict: Vec<_> = inputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    assert!(ritk_io::scan_dicom_part10_bytes(&strict).is_err());
    Ok(())
}

#[test]
fn native_import_keeps_all_scalar_and_rgb_multiframe_samples() -> Result<()> {
    let root = tempfile::tempdir()?;
    for (name, framed) in [
        fixtures::write_multiframe(root.path(), 2, None)?,
        fixtures::write_color_multiframe(root.path())?,
    ] {
        let baseline = crate::dicom::loader::load_volume_from_bytes(&name, &framed)?;
        let bare = native(&framed, &TransferSyntaxKind::ExplicitVrLittleEndian)?;
        let loaded = crate::dicom::loader::load_volume_from_bytes(&name, &bare)?;
        assert_eq!(loaded.data, baseline.data);
        assert_eq!(loaded.shape, baseline.shape);
        assert_eq!(loaded.channels, baseline.channels);
        assert_eq!(loaded.spacing, baseline.spacing);
        assert_eq!(loaded.origin, baseline.origin);
        assert_eq!(loaded.direction, baseline.direction);
        assert_eq!(
            loaded.metadata.as_ref().context("metadata")?.slices[0]
                .preservation
                .source_framing,
            DicomSourceFraming::ReconstructedPart10
        );
    }
    Ok(())
}

#[test]
fn native_import_does_not_retry_a_corrupt_part10_or_exceed_the_retained_budget() -> Result<()> {
    let root = tempfile::tempdir()?;
    let (name, framed) = fixtures::write_multiframe(root.path(), 2, None)?;
    let bare = native(&framed, &TransferSyntaxKind::ExplicitVrLittleEndian)?;
    let budget = ritk_io::DicomReadBudget::try_new(ParseBudget::DEFAULT, bare.len(), 1 << 20)?;
    let error = ritk_io::scan_dicom_import_bytes_with_budget(&[(&name, &bare)], &budget)
        .expect_err("reconstructed header must count toward the retained ceiling");
    assert!(format!("{error:#}").contains("retained study bytes"));
    let mut corrupt = vec![0; 128];
    corrupt.extend_from_slice(b"DICM");
    corrupt.extend_from_slice(&bare);
    assert!(ritk_io::scan_dicom_import_bytes(&[(&name, &corrupt)]).is_err());
    Ok(())
}

#[test]
fn native_import_catalog_accepts_mixed_framing_and_ignores_only_sidecars() -> Result<()> {
    let root = tempfile::tempdir()?;
    let entries =
        fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)?;
    let mut inputs = Vec::new();
    for (index, (name, bytes)) in entries.into_iter().enumerate() {
        let wire = if index == 0 {
            native(&bytes, &TransferSyntaxKind::ImplicitVrLittleEndian)?
        } else {
            bytes
        };
        inputs.push((name, wire.into_boxed_slice()));
    }
    inputs.push(("notes.txt".to_owned(), Box::from(&b"not DICOM"[..])));
    let scan = ritk_io::scan_dicom_import_catalog_owned(inputs.clone().into_iter())?
        .pop()
        .context("mixed acquisition")?;
    assert_eq!(scan.metadata.slices.len(), 3);
    assert_eq!(
        scan.metadata
            .slices
            .iter()
            .filter(|slice| slice.preservation.source_framing
                == DicomSourceFraming::ReconstructedPart10)
            .count(),
        1
    );
    let volume = super::super::dicom_load::load_volume_from_borrowed_series(&scan)?;
    assert_study(&volume, "CT");
    inputs.push(("broken.dcm".to_owned(), Box::from(&b"not DICOM"[..])));
    assert!(ritk_io::scan_dicom_import_catalog_owned(inputs.into_iter()).is_err());
    Ok(())
}

#[test]
fn native_import_restores_only_missing_preamble_and_marks_provenance() -> Result<()> {
    let root = tempfile::tempdir()?;
    let (name, framed) = fixtures::write_multiframe(root.path(), 2, None)?;
    let source = framed[128..].to_vec();
    assert_eq!(&source[..4], b"DICM");
    let scan = ritk_io::scan_dicom_import_catalog_owned([(
        name.clone(),
        source.clone().into_boxed_slice(),
    )])?
    .pop()
    .context("preambleless acquisition")?;
    let slice = &scan.metadata.slices[0];
    assert_eq!(
        slice.preservation.source_framing,
        DicomSourceFraming::RestoredPreamble
    );
    let retained = slice.part10_bytes.as_ref().context("retained envelope")?;
    assert_eq!(&retained[..128], &[0; 128]);
    assert_eq!(&retained[128..], source.as_slice());
    let loaded = super::super::dicom_load::load_volume_from_borrowed_series(&scan)?;
    let expected = crate::dicom::loader::load_volume_from_bytes(&name, &framed)?;
    assert_eq!(loaded.data, expected.data);
    assert_eq!(loaded.shape, expected.shape);
    assert_eq!(loaded.origin, expected.origin);
    assert_eq!(loaded.spacing, expected.spacing);
    assert!(loaded
        .load_status("Loaded".into())
        .contains("Restored missing DICOM preamble"));

    let mut custom = framed;
    custom[..4].copy_from_slice(b"TEST");
    let scan =
        ritk_io::scan_dicom_import_catalog_owned([(name, custom.clone().into_boxed_slice())])?
            .pop()
            .context("application preamble")?;
    assert_eq!(
        scan.metadata.slices[0].preservation.source_framing,
        DicomSourceFraming::OriginalPart10
    );
    assert_eq!(
        scan.metadata.slices[0].part10_bytes.as_deref(),
        Some(custom.as_slice())
    );
    Ok(())
}
