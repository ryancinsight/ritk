//! Diagnostic messages identify the malformed attribute without identifying the source.

use super::fixtures::{image_instance_with_diffusion, DiffusionStack, SERIES};
use crate::DicomStudyCatalog;
use anyhow::Result;
use ritk_dicom::{dataset::DicomFile, ParseBudget, TransferSyntaxKind};

#[test]
fn source_free_catalog_preserves_the_diffusion_reason() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let folder = root.path().join("synthetic-patient-folder");
    std::fs::create_dir(&folder)?;
    let path = folder.join("synthetic-exam-name.dcm");
    let framed = image_instance_with_diffusion(
        Some(SERIES),
        1,
        17,
        "1.2.840.10008.5.1.4.1.1.4",
        "MR",
        [10, 20, 2],
        None,
        Some(DiffusionStack {
            b_value: f64::NAN,
            direction: [1., 0., 0.],
        }),
    );
    let file = DicomFile::parse(framed.clone().into(), &ParseBudget::DEFAULT)?;
    let mut native = Vec::new();
    file.write_dataset(&mut native, &TransferSyntaxKind::ExplicitVrLittleEndian)?;
    drop(arrange);
    for bytes in [native, framed] {
        std::fs::write(&path, bytes)?;
        let error = tracing::info_span!("act")
            .in_scope(|| DicomStudyCatalog::scan(&folder))
            .expect_err("non-finite diffusion b-value");
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(error.to_string(), "DICOM Diffusion b-value is not finite");
        let diagnostic = format!("{error:#}");
        for original in ["synthetic-patient-folder", "synthetic-exam-name", SERIES] {
            assert!(!diagnostic.contains(original));
        }
    }
    Ok(())
}
