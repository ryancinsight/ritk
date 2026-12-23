//! Atomic in-memory equivalent of a selected directory export.
use super::{coded_study, study::source_identifiers, verify, AnonymizeOptions, TextMaskReport};
use crate::format::dicom::export_source::numbered_instance_path;
use anyhow::{ensure, Result};
use ritk_dicom::{dataset::DicomFile, ParseBudget};
use std::{collections::BTreeSet, path::Path};

/// Export one admitted selection in source-path order with neutral names.
/// Serialized copies pass the directory export's per-object and cross-instance
/// checks before any bytes are returned. Supply a unique salt per export.
///
/// # Errors
/// Rejects empty selections, malformed instances, encoding and verification failures.
pub fn anonymize_dicom_buffers(
    files: Vec<(&Path, &[u8])>,
    options: &AnonymizeOptions,
) -> Result<Vec<(String, Vec<u8>)>> {
    export(
        files,
        options,
        None,
        None,
        &mut super::text_masking::AllLines,
    )
}

type DicomCopies = Vec<(String, Vec<u8>)>;

/// As [`anonymize_dicom_buffers`] with the same pixel masking and rejection
/// rules as [`super::anonymize_dicom_selection_with_text_masking`].
/// Every exported image still requires visual review before sharing.
///
/// # Errors
/// Fails the complete selection on any unsupported or unverified object.
pub fn anonymize_dicom_buffers_with_text_masking(
    files: Vec<(&Path, &[u8])>,
    options: &AnonymizeOptions,
) -> Result<(DicomCopies, TextMaskReport)> {
    let mut report = TextMaskReport::default();
    let copies = export(
        files,
        options,
        None,
        Some(&mut report),
        &mut super::text_masking::AllLines,
    )?;
    Ok((copies, report))
}

pub(super) fn export(
    mut files: Vec<(&Path, &[u8])>,
    options: &AnonymizeOptions,
    mut audit: Option<&mut coded_study::Audit>,
    mut report: Option<&mut TextMaskReport>,
    editor: &mut impl super::TextMaskEditor,
) -> Result<Vec<(String, Vec<u8>)>> {
    ensure!(!files.is_empty(), "no instances selected");
    files.sort_by_key(|(path, _)| *path);
    let mut copies = Vec::with_capacity(files.len());
    let mut prohibited = BTreeSet::new();
    for (_, bytes) in files {
        let source = if audit.is_some() {
            coded_study::parse_source(bytes)?
        } else {
            DicomFile::parse(bytes.to_vec().into(), &ParseBudget::DEFAULT)?
        };
        source_identifiers(&source, options, &mut prohibited);
        if !super::study::exportable(&source, options)? {
            continue;
        }
        let (object, _, original) =
            coded_study::rewrite(source, options, audit.as_deref_mut(), |object| {
                if let Some(mask) = report.as_deref_mut() {
                    mask.apply(
                        object,
                        options,
                        editor,
                        None::<&mut super::text_masking::ProgressFn>,
                    )
                } else {
                    Ok(())
                }
            })?;
        let mut output = Vec::new();
        object.write_all(&mut output)?;
        if let (Some(audit), Some(original)) = (audit.as_deref_mut(), original) {
            audit.compare(
                &original,
                &coded_study::parse(output.clone())?,
                &options.patient_id,
            )?;
        }
        let name = numbered_instance_path(Path::new(""), copies.len() + 1);
        copies.push((name.to_string_lossy().into_owned(), output));
    }
    ensure!(!copies.is_empty(), "no eligible images");
    let gate = verify::VerifyOptions {
        prohibited_values: prohibited.into_iter().collect(),
        ..Default::default()
    };
    let reports = copies
        .iter()
        .map(|(name, bytes)| {
            let obj = DicomFile::parse(bytes.clone().into(), &ParseBudget::DEFAULT)?;
            Ok(verify::verify_object(&obj, Path::new(name), &gate))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        verify::instance_set::verify_reports(reports).is_empty(),
        "exported DICOM instances failed verification"
    );
    Ok(copies)
}
